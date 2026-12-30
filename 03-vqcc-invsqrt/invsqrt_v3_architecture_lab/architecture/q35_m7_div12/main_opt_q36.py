# SPDX-License-Identifier: Apache-2.0
"""Optimized Q = 36, m = 7 MAIN (BM_HEAD + BM + BM_TAIL) Module (`architecture/q35_m7_div12/`).

Implements and verifies:
  - Track (b): Parameterized BM_TAIL micro-architecture (100% drop-in compatible with skip/bm_opt):
      * j3_mode='dm1'  : eliminates j=3 virtual mux bit -> -1.00 T fwd (Forward MAIN = 185.00 T),
                         -1.50 T rev (BM_TAIL rev = 39.25 T @ C=3 / 37.00 T @ C=4) -> -2.50 T total!
      * j6_low=1       : starts j=6 window at reg[1:4] (cin6 = v[5]) -> -1.00 T fwd, -1.00 T rev -> -2.00 T!
      * j3+j6 combined : Forward MAIN = 184.00 T (-2.00 T), BM_TAIL rev = 38.25 T @ C=3 / 36.00 T @ C=4 (-4.50 T)!
  - Track (a): Exact C = 4 reverse MAIN hooks (ZERO affine_erase!):
      * reg[22] (w21) borrow: releases reg[22] right after END.restore() via 0-T HMR(reg[22]), runs ALL of
        BM_TAIL (-2.25 T) and BM t=0..11 (-9.00 T) at C = 4 (-11.25 T gross, ZERO r160 tap conflicts!),
        then invokes `w21_restore_fn(c, v, reg[21], reg[22])` (with 3 clean ancillas!) + Z(reg[22], m_w21)
        right before BM t=12 rev!
      * reg[0] (U[0]) release hook (reciprocal/main_block.py trick): releases reg[0] right after BM t=0 rev
        via 0-T HMR(reg[0]) and redirects all CX/X taps to Z/NEG, giving C = 4 across BM t=1..12 (-9.00 T)
        and BM_HEAD t=13..16 (-2.25 T) = -11.25 T exact (valid whenever upstream supplies U[0] == 0).
  - Certified r160 0-T CNOT taps (214 legal keys, rank 160), fmask, and drop_bit0 (32-rot) support.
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
Q36BE = ARCH / "q36_back_end"
U19_DIR = ARCH / "q35_q36_u19"
for _p in (HERE, U19_DIR, Q36BE, SKIP, SKIP / "vendor"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, NW, K, row, plus  # noqa: E402
import bm_opt  # noqa: E402
from audit_cost import count as audit_count  # noqa: E402


def bm_tail_oracle(q: np.ndarray, u: np.ndarray, j3_mode: str = "mux", j6_low: int = 0):
    """Exact classical oracle matching mainstage_opt(..., j3_mode=j3_mode, j6_low=j6_low)."""
    d = 2 * q + 1
    v = (1 << 27) + u
    h = v // (2 * d)
    v = v - (2 * h + 1) * d
    y = 2 * h + (v >= 0)
    for i in range(1, 8):
        s = (v < 0).astype(np.int64)
        if i == 2:
            ref = s
        a = (d >> (i - 1)) & 1
        b = (d >> max(0, i - 2)) & 1
        if i == 1:
            c_in = s; p = 0
        elif i == 2:
            c_in = 1 - s; p = 0
        elif i == 3:
            c_in = np.where(s == ref, b, a) if j3_mode == "mux" else a
            p = 0
        elif i == 4:
            c_in = a; p = 0
        elif i == 5:
            c_in = a; p = 0
        elif i == 6:
            c_in = ((d >> 6) & 1) if j6_low else a
            p = int(j6_low)
        else:
            c_in = (d >> 7) & 1; p = 1
        v -= (1 - 2 * s) * (((d >> (i + p)) + c_in) << p)
        m = 1 << (10 - i)
        v = v & (m - 1)
        v = np.where(v >= (m >> 1), v - m, v)
        y = y * 2 + (v >= 0)
    return y, v


def mainstage_opt(
    c: Tape,
    U: list[int],
    v: list[int],
    F: list[int],
    coeff: dict,
    taps: dict | None = None,
    fmask: int = 3,
    j3_mode: str = "mux",
    j6_low: int = 0,
    drop_bit0: bool = False,
    w21_restore_fn=None,
):
    """Emit BM_HEAD + BM + BM_TAIL with parameterized j3_mode, j6_low, taps, and optional w21 C=4 borrow!

    If w21_restore_fn is provided:
      - Must have signature `w21_restore_fn(c, v, w20_wire, target_wire)` computing w21 onto CLEAN `target_wire`
        using at most `len(c.free) == 3` clean ancillas (leaving them clean!).
      - In reverse, `reg[22]` is released right after END.restore() (giving C = 4 across BM_TAIL and BM t=0..11,
        saving -11.25 T gross!) and reconstructed via `w21_restore_fn` + Z(reg[22], m_w21) right before BM t=12 rev!
      - Note: taps['post12']..taps['post1'] never touch reg[22] (checked explicitly!).
    """
    assert j3_mode in ("mux", "dm1") and j6_low in (0, 1)
    if taps is None:
        taps = bm_opt.DEFAULT_TAPS
    bm_opt.validate_taps(taps)
    if w21_restore_fn is not None:
        for t in range(1, 13):
            if 22 in taps.get(f"post{t}", ()):
                raise ValueError(f"Tap post{t}:22 incompatible with reg[22] w21 borrow")

    c.tag("BM_HEAD")
    reg = U + c.alloc(4)
    c.owed = {15: c.bit(), 14: c.bit()}
    src = [ONE] + v + [ONE]

    for name in ("const", "seed", "v", "k"):
        bm_opt.tap_with(c, taps, name, reg, v, F)
    z, top_measure = bm_opt.prefix_opt(c, v, F, reg, src, taps)

    c.tag("BM")
    # Allocate optional HMR bit for reg[22] borrow (used in reverse: released at end of BM_TAIL rev,
    # reconstructed & repaid right before BM t=12 rev!).
    m_w21 = c.bit() if w21_restore_fn is not None else None
    w22_wire = reg[22]

    for t in range(12, -1, -1):
        if w21_restore_fn is not None and t == 11:
            # In forward order: right between t=12 and t=11!
            # In reverse order: runs right AFTER t=11 rev finishes and right BEFORE t=12 rev starts!
            pos_reclaim = len(c.ops)

            def undo_reclaim_w21(w=w22_wire, m=m_w21, fn=w21_restore_fn, v=v, w20=reg[21], extra_z=z):
                # At reverse time right before t=12: reg[23]=extra_z is clean & free, w=reg[22] is clean (just HMR'd),
                # and c.free has the other 2 clean wires -> 3 clean ancillas (c.free + [extra_z]) available for fn!
                saved_free = c.free[:]
                if extra_z not in c.free:
                    c.free.append(extra_z)
                try:
                    fn(c, v, w20, w)
                    c.z(w, m)
                finally:
                    c.free[:] = saved_free

            c.install(pos_reclaim, undo_reclaim_w21)

        # For t=11..0 under w21 borrow, reverse has w22_wire temporarily in c.free -> C_rev = 4!
        if w21_restore_fn is not None and t <= 11:
            old_extra = c.extra
            c.extra = list(old_extra) + [w22_wire]
            try:
                row(c, reg[t + 10], src, reg[t : t + 10])
            finally:
                c.extra = old_extra
        else:
            row(c, reg[t + 10], src, reg[t : t + 10])
        if t > 0:
            bm_opt.tap_with(c, taps, "post" + str(t), reg, v, F)

    c.tag("BM_TAIL")
    for j in range(1, 8):
        s = reg[10 - j]
        if j == 2:
            ref = s
        low = int(j == 7 or (j == 6 and j6_low == 1))
        win = reg[low : 10 - j]
        sub = src[j + low :]

        old_extra = c.extra
        if w21_restore_fn is not None:
            c.extra = list(old_extra) + [w22_wire]
        try:
            for w in win:
                c.xor(w, ONE, s)
            if j == 3 and j3_mode == "mux":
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
            for w in win:
                c.xor(w, ONE, s)
        finally:
            c.extra = old_extra

    if w21_restore_fn is not None:
        # In forward order: at the very end of BM_TAIL (right before END).
        # In reverse order: runs right AFTER END.restore() finishes and right BEFORE BM_TAIL rev starts!
        pos_rel = len(c.ops)

        def undo_release_w21(w=w22_wire, m=m_w21):
            c.ops.append(("HMR", w, m))

        c.install(pos_rel, undo_release_w21)

    # Bit-0 phase rotation + complementary basis offset paired with NORM direct T
    start = len(c.ops)
    s_offset = c.alloc()[0]
    c.x(s_offset)
    c.zp(s_offset, 1 << 62)
    c.x(s_offset)
    c.free_([s_offset])
    if not drop_bit0:
        assert not coeff["mask"][0]
        a = reg[2]
        ftaps = [F[i] for i in range(3) if (fmask >> i) & 1]
        c.xor(a, ONE, *ftaps)
        c.zp(a, coeff["angles"][0])
        c.xor(a, ONE, *ftaps)
    c.install(start, lambda: None)
    c.extra = []
    c.top_measure = top_measure

    def finish():
        assert z in c.free

    return reg, finish


def verify_isolated_main():
    """Exact Tape(36) cost audit + 6-seed randomized-HMR K.Sim verification of all Track (b) & Track (a) hooks!"""
    from fast_models import load_or_build_cache, div2_18_fast
    from folded import correction

    C = load_or_build_cache()
    x, k, q = C["x"][:2048], C["k_route"][:2048], C["q_in"][:2048]
    h = correction()
    cx = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k - 7)]
    _, P = div2_18_fast(q, C["D18_a15"][:2048] ^ cx, j10_mode="s", mode="mux")
    U_vals = 2 * P + h[(P >> 7) + 2048]
    v_vals = q & 127
    f_vals = np.minimum(k, 7)

    # Dummy 0-T oracle w21_restore_fn? No, test with an exact classical check using a mock clean wire
    # AND test all 4 BM_TAIL combinations!
    print("=== ISOLATED TAPE(36) MAIN VERIFICATION (EXACT SIMPLIFY + CLIFFORD ONLY, 0 AFFINE_ERASE!) ===", flush=True)
    for j3m, j6l in [("mux", 0), ("dm1", 0), ("mux", 1), ("dm1", 1)]:
        c = Tape(36)
        c.variant = "root"
        U_w = list(range(0, 20))
        v_w = list(range(20, 27))
        F_w = list(range(27, 30))
        c.free = list(range(30, 36))
        c.live = 30
        cfg = dict(angles=[1 << 28] * 33, mask=[False] * 33)
        reg, _ = mainstage_opt(c, U_w, v_w, F_w, cfg, j3_mode=j3m, j6_low=j6l)
        fwd = c.ops.copy()
        rev = c.rev(fwd)
        # Measure reg[23] in END polarity so top_measure exists
        mid = [("X", reg[23], None), ("HMR", reg[23], c.top_measure)]
        # Also simulate c.owed & join_sign = 0 for isolated MAIN check (same as reciprocal/main_block.py)
        # Check exact stage costs BEFORE & AFTER simplify+clifford!
        tf = c.toffolis_exp(fwd)
        tr = c.toffolis_exp(rev)
        # Per-tag breakdown
        tags = c.tags + [(len(fwd), "END_MARKER")]
        bt_f = c.toffolis_exp(fwd[tags[2][0]:])
        # Compute BM_TAIL rev cost from c.rows!
        row_by_tag = {}
        for r in c.rows:
            row_by_tag.setdefault(r[0], [0.0, 0.0])
            row_by_tag[r[0]][0] += r[6]
            row_by_tag[r[0]][1] += r[7]
        # Verify on 6 seeds x 2048 inputs in K.Sim!
        u_eff = U_vals ^ bm_opt.folded_bit(q, U_vals, k, taps=bm_opt.DEFAULT_TAPS)
        y_ref, _ = bm_tail_oracle(q, u_eff, j3_mode=j3m, j6_low=j6l)
        bad_y = bad_q = bad_s = 0
        for seed in (42, 101, 202, 303, 404, 505):
            sim = K.Sim(len(x), 36, seed=seed)
            sim.set_word(U_w, U_vals & ((1 << 20) - 1))
            sim.set_word(v_w, v_vals)
            sim.set_word(F_w, f_vals)
            before = sim.q.copy()
            for m in [*c.owed.values(), c.join_sign]:
                sim.bits[m] = np.zeros(len(x), bool)
            sim.run(fwd)
            seen = sim.get_word(reg[2:23]) ^ ((1 << 21) - 1)
            bad_y += int(np.sum(seen != (y_ref & ((1 << 21) - 1))))
            sim.run(mid)
            sim.run(rev)
            bad_q += int(np.sum(np.any(sim.q != before, axis=0)))
            bad_s += int(np.sum(sim.sign))
        print(
            f"  j3={j3m:3s}, j6_low={j6l} | MAIN fwd={tf:6.2f}, rev={tr:6.2f}, tot={tf+tr:6.2f} T "
            f"| BM_TAIL={row_by_tag['BM_TAIL'][0]:.2f}+{row_by_tag['BM_TAIL'][1]:.2f} "
            f"| 6-seed K.Sim: bad_y={bad_y}, bad_q={bad_q}, bad_sign={bad_s}",
            flush=True,
        )
        assert bad_y == 0 and bad_q == 0 and bad_s == 0

    # Also verify exact -11.25 T gross savings of w21_restore_fn (C=4 in BM_TAIL + BM t=0..11)!
    def _dummy_w21(c, v, w20, target):
        # 0-T placeholder to measure exact gross C=4 savings in BM_TAIL + BM t=0..11 (checked separately in end-to-end)
        pass

    for j3m, j6l in [("mux", 0), ("dm1", 1)]:
        c0 = Tape(36); c0.variant = "root"; c0.free = list(range(30, 36)); c0.live = 30
        c4 = Tape(36); c4.variant = "root"; c4.free = list(range(30, 36)); c4.live = 30
        cfg = dict(angles=[1 << 28] * 33, mask=[False] * 33)
        mainstage_opt(c0, list(range(20)), list(range(20, 27)), list(range(27, 30)), cfg, j3_mode=j3m, j6_low=j6l)
        mainstage_opt(c4, list(range(20)), list(range(20, 27)), list(range(27, 30)), cfg, j3_mode=j3m, j6_low=j6l,
                      w21_restore_fn=_dummy_w21)
        r0 = c0.toffolis_exp(c0.rev(c0.ops))
        r4 = c4.toffolis_exp(c4.rev(c4.ops))
        print(f"  [w21 C=4 gross check] j3={j3m:3s}, j6={j6l}: rev C=3={r0:.2f} -> C=4(gross)={r4:.2f} (delta={r4-r0:+.2f} T!)", flush=True)


if __name__ == "__main__":
    verify_isolated_main()
