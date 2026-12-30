# SPDX-License-Identifier: Apache-2.0
"""Q = 36, m = 7 post-DIV2 FOLD_K (`saturate_post_div2_coarse`), MAIN (`bm_opt.mainstage`),
and END (`endpoint_coarse` using `endpoint_opt.unscale_opt` + `router_lin.route_lin`).

Key fixes & guarantees:
  - `saturate_post_div2_coarse`: properly binds `c.fold_e_phase` via `("HMR", e, c.fold_e_phase)`
    so `front_start_opt`'s `NORM` reverse pays `e = [k >= 7]` cleanly at 0.00 T (0 residual signs!).
  - `endpoint_coarse`: uses `router_lin.route_lin` (101.00 T, zero k=9 `extra<<11` drift patch)
    and `endpoint_opt.unscale_opt` (9.00 T Rank-2 Q2 or 9.50 T Stump-CCZ).
  - Read-only imports from sibling architectures (zero upstream edits).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

for _k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
Q36BE = ARCH / "q36_back_end"
Q36LIN = ARCH / "q36_lin_sub58"
for _p in (SKIP / "vendor", SKIP, Q36BE, Q36LIN, HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape  # noqa: E402
from endpoint import recode as skip_recode  # noqa: E402
from scale import (  # noqa: E402
    _fi_from_masks,
    _xor_mask,
    _and_affine_pair,
    _and_wire_affine,
    _z_mask,
    _cz_affine_pair,
    _ccz_affine_triple,
    project,
    drop,
)
import bm_opt  # noqa: E402
import endpoint_opt  # noqa: E402
import router_lin  # noqa: E402


def saturate_post_div2_coarse(c: Tape, F, P, v, masks):
    """Post-DIV2 FOLD_K: compresses F[0..3] -> F[0..2], applies P ^ (0, 1, 2), emits S on k==9,
    and properly binds `c.fold_e_phase` for NORM reverse!
    Entry: 6 free wires (P:19, v:7, F:4 -> 30 live).
    Exit : 7 free wires (P:19, v:7, F:3 -> 29 live).
    Cost : 1.00 T fwd + 9.00 T (Rank-2) / 9.50 T (Stump-CCZ) rev = 10.00-10.50 T!
    """
    assert len(F) == 4 and len(P) == 19 and len(v) == 7 and len(c.free) >= 6
    c.tag("FOLD_K")
    a, b, d, g = F
    start = len(c.ops)
    c.low_debt = c.bit()
    c.scale_debt = c.bit()

    # Forward (1.00 T): i_w = [k == 8], g = [k >= 8], g ^ i_w = [k == 9]
    i_w = c.and_compute(g, a)       # [k == 9], 1.00 T
    c.cx(g, i_w)                    # [k == 8]
    c.cx(i_w, a); c.cx(g, b); c.cx(g, d)
    c.cx(i_w, P[0]); c.xor(P[1], g, i_w)
    c.cx(g, i_w); c.zp(i_w, 1 << 62); c.cx(g, i_w)
    mg = c.hmr(g)
    mi = c.hmr(i_w)
    c.free_([g, i_w])

    signals = list(P) + list(v)  # 26 wires
    q1 = _fi_from_masks(len(signals), masks["q1_masks"])
    p8 = masks["p9"]

    def rebuild():
        assert len(c.free) >= 7 and g in c.free
        c.reclaim([g])                       # 6 free
        first = c.and_compute(a, b)          # 1 T (5 free)
        e = c.and_compute(first, d)          # 1 T (4 free)
        c.and_erase(a, b, first)             # 0 T (5 free!)
        t0 = project(c, signals, q1)         # 1 T (4 free)
        e1 = c.and_compute(e, t0)            # 1 T (3 free)

        if masks["q2_kind"] == "rank2":
            L0_m, A1_m, B1_m, A2_m, B2_m = masks["q2_masks"]
            t1, tq = c.alloc(2)              # 1 free
            _and_affine_pair(c, signals, A1_m, B1_m, t1)  # 1 T
            _and_affine_pair(c, signals, A2_m, B2_m, tq)  # 1 T
            c.cx(t1, tq)
            _xor_mask(c, signals, L0_m, tq)
            m_t1 = c.hmr(t1); c.free_([t1])
            _cz_affine_pair(c, signals, A1_m, B1_m, m_t1)
            c.and_compute(e1, tq, g)         # 1 T -> g = [k >= 8]
            m_tq = c.hmr(tq); c.free_([tq])
            _z_mask(c, signals, L0_m, m_tq)
            _cz_affine_pair(c, signals, A1_m, B1_m, m_tq)
            _cz_affine_pair(c, signals, A2_m, B2_m, m_tq)
        elif masks["q2_kind"] == "stump":
            L0_b, w2_m, L0_m, La_m, Lb_m = masks["q2_masks"]
            t1, tq = c.alloc(2)
            _and_affine_pair(c, signals, La_m, Lb_m, t1)  # 1 T
            _xor_mask(c, signals, L0_m, t1)
            _and_wire_affine(c, signals, t1, w2_m, tq)    # 1 T
            _xor_mask(c, signals, L0_b, tq)
            m_t1 = c.hmr(t1); c.free_([t1])
            _z_mask(c, signals, L0_m, m_t1)
            _cz_affine_pair(c, signals, La_m, Lb_m, m_t1)
            c.and_compute(e1, tq, g)         # 1 T -> g = [k >= 8]
            m_tq = c.hmr(tq); c.free_([tq])
            _z_mask(c, signals, L0_b, m_tq)
            _cz_affine_pair(c, signals, w2_m, L0_m, m_tq)
            _ccz_affine_triple(c, signals, w2_m, La_m, Lb_m, m_tq)  # 0.5 T
        else:
            raise ValueError(f"Unknown q2_kind: {masks['q2_kind']}")

        # Clean 0.00 T erase of e1 and t0, then HMR e into c.fold_e_phase (paid in NORM reverse at 0.00 T!)
        c.and_erase(e, t0, e1)               # 0 T (4 free)
        drop(c, signals, q1, t0)             # 0 T (5 free)
        if hasattr(c, "fold_e_phase"):
            c.ops.append(("HMR", e, c.fold_e_phase))
            c.free_([e])                     # 0 T (6 free!)
        else:
            first2 = c.and_compute(a, b)
            c.and_erase(first2, d, e)
            c.and_erase(a, b, first2)

        # Compute i_r = g & p8 = [k == 8] (2.00 T)
        h = project(c, signals, p8)          # 1 T (5 free)
        i_r = c.and_compute(g, h)            # 1 T (4 free)
        drop(c, signals, p8, h)              # 0 T (5 free)

        # Pay debts and undo CODE + saturation + erase i_r in 0.00 T
        c.z(i_r, mi)
        c.z(g, mg)
        c.z(g, c.scale_debt)
        c.cx(i_r, P[0]); c.xor(P[1], g, i_r)
        c.cx(i_r, a); c.cx(g, b); c.cx(g, d)
        c.z(a, c.low_debt)
        c.x(a); c.and_erase(a, g, i_r); c.x(a)  # 0 T (6 free!)

    c.install(start, rebuild)
    return F[:3]


def mainstage_coarse(c: Tape, U, v, F, coeff, taps, fmask=3, drop_bit0=False):
    """Run bm_opt.mainstage (415.25 T) with explicit physical r160 taps."""
    return bm_opt.mainstage(c, U, v, F, coeff, taps=taps, fmask=fmask, drop_bit0=drop_bit0)


def endpoint_coarse(c: Tape, F, v, reg, coeff, unscale_masks=None):
    """Full Q = 36 END stage using skip_recode (20.50 T) + endpoint_opt.unscale_opt (9.00 T Rank-2)
    + router_lin.route_lin (101.00 T, zero k=9 extra<<11 drift patch) = 130.50 T!"""
    c.tag("END")
    ledger = {}
    i = len(c.ops)
    word, restore = skip_recode(c, v, reg)

    def record(label):
        nonlocal i
        ledger[label] = c.toffolis_exp(c.ops[i:])
        i = len(c.ops)

    record("digits")
    if unscale_masks is None:
        unscale_masks = coeff.get("unscale_masks")
    assert unscale_masks is not None, "unscale_masks must be provided!"
    flags, close = endpoint_opt.unscale_opt(c, F, word, v, reg[:2], unscale_masks)
    record("class")
    assert coeff["mode"] == 4
    k9 = router_lin.route_lin(c, flags, word, coeff)
    record("rotations")
    close(k9)
    record("unclass")
    restore()
    record("undigits")
    return ledger
