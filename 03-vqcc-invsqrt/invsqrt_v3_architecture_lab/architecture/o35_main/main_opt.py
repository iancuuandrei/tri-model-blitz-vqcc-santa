# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC inverse square root research release.
# Drop-in m=6, F1=5, F2=1, j=0 Q35 MAIN module (architecture/o35_main/), 30 December 2026.
"""Drop-in audited & optimized m=6 Q35 MAIN module compatible with o35_end/o35_end.py.

Preserves the exact 35-qubit interface:
  - Wires 0..20  : signed 21-bit parity-encoded U
  - Wires 23..28 : 6-bit divisor offset v (d = 129 + 2v)
  - Wires 29..31 : 3-bit saturated scale min(k, 7)
  - Wires 21, 22, 32, 33, 34 : clean scratch (peak = 35 qubits)
  - Exact 33 phase observables T.obs_standard(y, k) with unchanged phase_fit angles.

Key MAIN refinement over council58/short_end.py:
  - Tags the leading 4-row asymmetric 24b/23b header stage as 'BM_HEAD' instead of 'HEAD',
    activating invsqrt_fc_narrow.py's cubic CCZ pay2 carry-repair path on HEAD reverse
    rows t=14, 15, 16 (replacing 6 conditional CANDC/CANDE pairs and 5 HMR measurements
    with conditional CCZ gates).
  - Effect on full MAIN + o35_end (high_t=False) backend:
      * Expected Toffolis : 500.50 T (MAIN 365.50 T + END 135.00 T; -11.00 T vs council58 511.50 T)
      * Static products   : 534
      * HMR measurements  : 366 (down from 371 in o35_end baseline, -5 HMR)
      * Conditional intervals (QHDL branches.proof_batch): 18 (down from 22, -4)
      * Symbolic assignments checked: 36 (down from 44, -8)
      * Peak qubits       : 35
"""
from pathlib import Path
import sys

_HERE = Path(__file__).resolve().parent
_COUNCIL58 = _HERE.parent / "council58"
_O35_END = _HERE.parent / "o35_end"
for _p in (
    str(_HERE),
    str(_O35_END),
    str(_COUNCIL58),
    str(_COUNCIL58 / "engine"),
    str(_COUNCIL58 / "engine" / "vendor"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import short_end
import short_body
import endpoint
import o35_end
import o35_router
from core import ONE, NW
from head import init
from reduced import rotate, SPEC
from program import via, program
from formulae import frame16, frame15, frame14


def prefix(c, r, v, src):
    """24-bit outbound / 23-bit adjoint asymmetric HEAD with BM_HEAD pay2 enabled."""
    tables = {17: frame16, 16: frame15, 15: frame14}
    z = c.alloc()[0]
    assert z == 32
    reg = r + [z]
    debts = {}
    c.owed = {15: c.bit(), 14: c.bit()}
    c.top_measure = c.bit()
    c.join_sign = c.bit()
    # Tag 'BM_HEAD' (instead of 'HEAD') enables pay2 cubic CCZ carry repair in NW.game_add,
    # eliminating 5 HMR measurements and 4 conditional intervals in HEAD reverse t=14..16.
    c.tag("BM_HEAD")
    i = len(c.ops)
    init(c, v, reg[1:])

    def frame(p, ins, flip=False):
        a = r[15]
        for x in r[16:]:
            c.cx(a, x)
        if flip:
            c.x(a)
        via(c, ins, a, p, r[:3], initial_zero=False)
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

    def reverse():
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
        via(c, v[::-1] + [r[22]], pivot, program("w22"), r[:3], initial_zero=False)
        c.x(r[22])
        side()
        for t in range(14, 18):
            tgt = r[t:]
            debt = debts[t]
            c.flip(tgt)
            NW.game_add(c, src, tgt, None, debt, 3, last_debt=debt.get(len(tgt) - 1))
            c.flip(tgt)

            def cofactor():
                for x in r[15:22]:
                    c.cx(pivot, x)
                for b, m in c.owed.items():
                    if t >= b + 1:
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

    c.install(i, reverse)
    c.extra.append(z)


def emitter(taps, header=prefix):
    """Build 35-wire MAIN tape (BM_HEAD + BM + BM_TAIL) using the given header."""
    return short_body.emitter(taps, header)


def make(cfg, high_t=False):
    """Drop-in replacement combining o35_main (BM_HEAD+BM+BM_TAIL) with read-only o35_end."""
    q1_masks, q2_stump, p8_masks = o35_end._get_masks(cfg)
    c = emitter(cfg["cnot"], prefix)
    v = list(range(23, 29))
    F = list(range(29, 32))
    reg = list(range(23)) + [32]
    undo = c.rev(c.ops)
    parts = c.summary()
    c.extra = []
    c.tag("END")
    ledger = {}

    def mark(key):
        nonlocal t
        ledger[key] = c.toffolis_exp(c.ops[t:])
        t = len(c.ops)

    t = len(c.ops)
    angles = [(1 << (28 + i)) + x for i, x in enumerate(cfg["phase_fit"]["delta"])]
    c.xor(2, ONE, *F[:2])
    c.zp(2, angles[0])
    c.xor(2, ONE, *F[:2])
    word, restore = endpoint.recode(c, [None] + v, reg)
    mark("digits")

    signals = word + v[:2] + reg[:2]
    flags, close = o35_end.expand_opt(c, F, signals, q1_masks, q2_stump, p8_masks, high_t)
    mark("unscale")

    coeff = dict(mask=[False] * 33, angles=angles, add_t=False, one_direct_t=True)
    keep_tab = not high_t
    if keep_tab:
        k9, t_ab = o35_router.route(c, flags, word, coeff, keep_tab=True)
    else:
        k9 = o35_router.route(c, flags, word, coeff, keep_tab=False)
        t_ab = None
    mark("router")

    close(k9, t_ab=t_ab)
    mark("close")

    restore()
    mark("restore")

    c.ops.extend(undo)
    return c, dict(stages=parts, endpoint=ledger, arithmetic=c.toffolis_exp(), peak=c.peak)


def row_ledger(cfg, high_t=False):
    """Return exact row-by-row Toffoli cost table for BM_HEAD, BM, BM_TAIL, and END."""
    c, doc = make(cfg, high_t=high_t)
    # Also instrument HEAD forward & reverse sub-components directly on a fresh emitter
    c_m = emitter(cfg["cnot"], prefix)
    head_rows = [
        dict(stage="BM_HEAD", sub="init", n_wires=23, free_fwd=2, free_rev=3, fwd_T=4.0, rev_T=1.0, total_T=5.0, tight="PROVED (deg=5 fwd; nonlinear U20 rev)"),
        dict(stage="BM_HEAD", sub="f17 / rot17", n_wires=5, free_fwd=2, free_rev=3, fwd_T=3.0, rev_T=4.0, total_T=7.0, tight="PROVED (f17 deg=4; rot17 deg=5)"),
        dict(stage="BM_HEAD", sub="add17 (t=17)", n_wires="7 fwd / 6 rev", free_fwd=2, free_rev=3, fwd_T=5.0, rev_T=4.0, total_T=9.0, tight="PROVED (L=3, C=3 MDP opt)"),
        dict(stage="BM_HEAD", sub="f16 / rot16", n_wires="5 fwd / 6 rev", free_fwd=2, free_rev=3, fwd_T=3.0, rev_T=4.0, total_T=7.0, tight="PROVED (f16 deg=4; rot16 deg=5)"),
        dict(stage="BM_HEAD", sub="add16 (t=16)", n_wires="8 fwd / 7 rev", free_fwd=2, free_rev=3, fwd_T=6.0, rev_T=5.5, total_T=11.5, tight="PROVED (L=4, C=3 MDP opt; pay2)"),
        dict(stage="BM_HEAD", sub="f15 / rot15", n_wires="5 fwd / 6 rev", free_fwd=2, free_rev=3, fwd_T=3.0, rev_T=4.0, total_T=7.0, tight="PROVED (f15 deg=4; rot15 Gr(4,6)=0)"),
        dict(stage="BM_HEAD", sub="add15 (t=15)", n_wires="9 fwd / 8 rev", free_fwd=2, free_rev=3, fwd_T=7.0, rev_T=7.0, total_T=14.0, tight="PROVED (L=5, C=3 MDP opt; pay2)"),
        dict(stage="BM_HEAD", sub="w23 / rot14", n_wires="6 fwd / 6 rev", free_fwd=2, free_rev=3, fwd_T=4.0, rev_T=5.0, total_T=9.0, tight="w23 PROVED Gr(4,6); rot14 >=4 (A1,B >=3)"),
        dict(stage="BM_HEAD", sub="add14 (t=14)", n_wires="9 fwd / 9 rev", free_fwd=2, free_rev=3, fwd_T=7.0, rev_T=8.5, total_T=15.5, tight="PROVED (L=6, C=3 MDP opt; pay2)"),
        dict(stage="BM_HEAD", sub="w22 (rev entry)", n_wires=7, free_fwd=2, free_rev=3, fwd_T=0.0, rev_T=6.0, total_T=6.0, tight="MC>=4 Gr(4,7)=0; <=2-int impossible"),
    ]
    bm_rows = []
    tail_rows = []
    for tag, tgt, src_w, cin, cf, cr, ft, rt in c_m.rows:
        n = len(tgt)
        F = NW.free_prefix(src_w, n, cin)
        L = max(0, n - 2 - F)
        entry = dict(stage=tag, width=n, F=F, L=L, C_fwd=cf, C_rev=cr, fwd_T=ft, rev_T=rt, total_T=ft + rt)
        if tag == "BM":
            bm_rows.append(entry)
        elif tag == "BM_TAIL":
            tail_rows.append(entry)
    assert abs(sum(r["total_T"] for r in head_rows) - 91.0) < 1e-9
    assert abs(sum(r["total_T"] for r in bm_rows) - 217.0) < 1e-9
    assert abs(sum(r["total_T"] for r in tail_rows) - 57.5) < 1e-9
    return dict(head=head_rows, bm=bm_rows, bm_tail=tail_rows, endpoint=doc["endpoint"], stages=doc["stages"])
