# SPDX-License-Identifier: Apache-2.0
"""Post-DIV2 scale compression (`RELEASE` + `FOLD_K`) for Q36 m=7 linear DIV1_lin + DIV2.

Key properties:
  - `emit_release_rare(c, F)`: 0.00 T `and_erase(F[0], F[3], c.rare)` before DIV2, freeing 1 wire so DIV2 runs at C = 6!
  - `saturate_post_div2(c, F, P, v, masks)`:
      * Forward: 1.00 T (`k9 = F[3] & F[0]`), compresses F(4)->F(3), applies P ^ (0, 1, 2), emits S(1<<62) on k==9,
        HMRs g and i -> frees 2 wires (6 -> 7 clean free wires entering FIVE!).
      * Reverse: 9.00 T (Rank-2 Q2) or 9.50 T (Stump-CCZ Q2), 100% self-contained (ZERO open debts, ZERO scale_holds,
        ZERO retire needed — uses all 7 free wires to keep first, e, t0, e1 live and erase them in 0.00 T!).
      * Compatible 100% with endpoint_opt.unscale_opt (`c.low_debt`, `c.scale_debt` handoff).
"""
from __future__ import annotations

import os, sys
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
ARCH = HERE.parent
SKIP = ARCH / "council58" / "skip"
BACK = ARCH / "q36_back_end"
for _p in (HERE, SKIP, SKIP / "vendor", BACK):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from core import Tape, ONE, K
from rare import cols
from scale import (
    _fi_from_masks, _xor_mask, _and_affine_pair, _and_wire_affine,
    _z_mask, _cz_affine_pair, _ccz_affine_triple, project, drop, projection,
)
import endpoint_opt


def emit_release_rare(c: Tape, F):
    """0.00 T release of NORM's `c.rare = F[0] & F[3]` right before DIV2 (frees 6th wire for DIV2!)."""
    c.tag("RELEASE")
    at = len(c.ops)
    c.and_erase(F[0], F[3], c.rare)
    c.install(at, lambda: None)


def synth_post_div2_masks(P_255, q_255, k_255, seed=20261230, try_rank2=True, rank2_trials=2000):
    """Synthesize exact (Q1, Q2, p8) masks on 26 signals `cols(P, 19) + cols(v, 7)` for x = 1..255.
    NOTE: P_255 MUST be the post-CODE `P ^ (0, 1, 2)` value (which is what rebuild sees in reverse!).
    """
    assert len(P_255) == 255 and len(q_255) == 255 and len(k_255) == 255
    v_255 = np.asarray(q_255, dtype=np.int64) - 128
    # Verify injectivity of (P_255, v_255) on x=1..255!
    pairs = set(zip(P_255.tolist(), v_255.tolist()))
    assert len(pairs) == 255, f"Duplicate (P, v) pairs on x=1..255: {len(pairs)}/255!"
    sig_bits = cols(np.asarray(P_255, dtype=np.int64), 19) + cols(v_255, 7)
    # endpoint_opt.synth_unscale_masks fits:
    #   Q1 & Q2 == [k >= 8] on x=1..255
    #   p9      == [k != 9] == [k == 8] on x=1..63!
    masks = endpoint_opt.synth_unscale_masks(
        sig_bits, np.asarray(k_255, dtype=np.int64), np.asarray(k_255, dtype=np.int64),
        seed=seed, try_rank2=try_rank2, rank2_trials=rank2_trials,
    )
    verify_post_div2_masks(masks, P_255, q_255, k_255)
    return masks


def verify_post_div2_masks(masks, P_255, q_255, k_255):
    v_255 = np.asarray(q_255, dtype=np.int64) - 128
    sig_bits = cols(np.asarray(P_255, dtype=np.int64), 19) + cols(v_255, 7)
    X = np.column_stack([np.ones(255, dtype=np.uint8)] + [np.asarray(b, dtype=np.uint8) for b in sig_bits])
    q1 = _fi_from_masks(26, masks["q1_masks"])
    q1_v = projection(sig_bits, q1)
    if masks["q2_kind"] == "stump":
        L0_b, w2_m, L0_m, La_m, Lb_m = masks["q2_masks"]
        q2_v = endpoint_opt._eval_mask(X, L0_b) ^ (
            endpoint_opt._eval_mask(X, w2_m)
            & (endpoint_opt._eval_mask(X, L0_m) ^ (endpoint_opt._eval_mask(X, La_m) & endpoint_opt._eval_mask(X, Lb_m)))
        )
    elif masks["q2_kind"] == "rank2":
        L0_m, A1, B1, A2, B2 = masks["q2_masks"]
        q2_v = (
            endpoint_opt._eval_mask(X, L0_m)
            ^ (endpoint_opt._eval_mask(X, A1) & endpoint_opt._eval_mask(X, B1))
            ^ (endpoint_opt._eval_mask(X, A2) & endpoint_opt._eval_mask(X, B2))
        )
    else:
        raise ValueError(masks["q2_kind"])
    assert np.array_equal(q1_v & q2_v, (np.asarray(k_255) >= 8).astype(int)), "POST_DIV2 Q1&Q2 mismatch!"
    p8_v = projection([w[:63] for w in sig_bits], masks["p9"])
    assert np.array_equal(p8_v, (np.asarray(k_255[:63]) == 8).astype(int)), "POST_DIV2 p8 mismatch!"
    return True


def saturate_post_div2(c: Tape, F, P, v, masks):
    """Post-DIV2 FOLD_K: compresses F[0..3] -> F[0..2], applies P ^ (0, 1, 2), emits S on k==9.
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

    # Forward (1.00 T): i = g & ~a = [k == 8]; g = [k >= 8]; g ^ i = [k == 9]
    i_w = c.and_compute(g, a)       # [k == 9], 1.00 T
    c.cx(g, i_w)                    # now i_w = [k == 8]!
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
        # Entry: 7 free wires (g is in c.free!). Keep first, e, t0, e1 ALL live -> 0-T clean uncompute!
        assert len(c.free) >= 7 and g in c.free
        c.reclaim([g])  # g will hold [k >= 8]; 6 free left!
        first = c.and_compute(a, b)          # 1 T (5 free)
        e = c.and_compute(first, d)          # 1 T (4 free)
        t0 = project(c, signals, q1)         # 1 T (3 free)
        e1 = c.and_compute(e, t0)            # 1 T (2 free)

        if masks["q2_kind"] == "rank2":
            L0_m, A1_m, B1_m, A2_m, B2_m = masks["q2_masks"]
            t1, tq = c.alloc(2)              # 0 free
            _and_affine_pair(c, signals, A1_m, B1_m, t1)  # 1 T
            _and_affine_pair(c, signals, A2_m, B2_m, tq)  # 1 T
            c.cx(t1, tq)
            _xor_mask(c, signals, L0_m, tq)
            m_t1 = c.hmr(t1); c.free_([t1])  # 1 free
            _cz_affine_pair(c, signals, A1_m, B1_m, m_t1)
            c.and_compute(e1, tq, g)         # 1 T -> writes g = e1 & tq!
            m_tq = c.hmr(tq); c.free_([tq])  # 2 free
            _z_mask(c, signals, L0_m, m_tq)
            _cz_affine_pair(c, signals, A1_m, B1_m, m_tq)
            _cz_affine_pair(c, signals, A2_m, B2_m, m_tq)
        elif masks["q2_kind"] == "stump":
            L0_b, w2_m, L0_m, La_m, Lb_m = masks["q2_masks"]
            t1, tq = c.alloc(2)              # 0 free
            _and_affine_pair(c, signals, La_m, Lb_m, t1)  # 1 T
            _xor_mask(c, signals, L0_m, t1)
            _and_wire_affine(c, signals, t1, w2_m, tq)    # 1 T
            _xor_mask(c, signals, L0_b, tq)
            m_t1 = c.hmr(t1); c.free_([t1])
            _z_mask(c, signals, L0_m, m_t1)
            _cz_affine_pair(c, signals, La_m, Lb_m, m_t1)
            c.and_compute(e1, tq, g)         # 1 T
            m_tq = c.hmr(tq); c.free_([tq])
            _z_mask(c, signals, L0_b, m_tq)
            _cz_affine_pair(c, signals, w2_m, L0_m, m_tq)
            _ccz_affine_triple(c, signals, w2_m, La_m, Lb_m, m_tq)  # 0.5 T
        else:
            raise ValueError(masks["q2_kind"])

        # Clean 0.00 T uncompute of e1, t0, e, first!
        c.and_erase(e, t0, e1)               # 0 T (3 free)
        drop(c, signals, q1, t0)             # 0 T (4 free)
        c.and_erase(first, d, e)             # 0 T (5 free)
        c.and_erase(a, b, first)             # 0 T (6 free)

        # Compute i_r = g & p8 = [k == 8] (2.00 T)
        h = project(c, signals, p8)          # 1 T (5 free)
        i_r = c.and_compute(g, h)            # 1 T (4 free)
        drop(c, signals, p8, h)              # 0 T (5 free)

        # Pay measurement debts and undo CODE + saturation + erase i_r in 0.00 T!
        c.z(i_r, mi)
        c.z(g, mg)
        c.z(g, c.scale_debt)
        c.cx(i_r, P[0]); c.xor(P[1], g, i_r)
        c.cx(i_r, a); c.cx(g, b); c.cx(g, d)
        c.z(a, c.low_debt)
        c.x(a); c.and_erase(a, g, i_r); c.x(a)  # 0 T (6 free!)

    c.install(start, rebuild)
    return F[:3]


def self_test():
    from screen_front import norm_root_m7_full, div2_m7_from_D19
    from screen_sandwich_3m import div1_f5_dm1
    xs_255 = np.arange(1, 256, dtype=np.int64)
    k255, q255, dl255 = norm_root_m7_full(xs_255)
    D255 = div1_f5_dm1(q255, dl255, "s")
    _, P0_255, _ = div2_m7_from_D19(q255, D255, F2=1, mux_upto=18)
    code255 = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k255 - 7)]
    P_255 = P0_255 ^ code255
    print("Synthesizing post-DIV2 FOLD_K masks (26 signals, x=1..255)...", flush=True)
    masks = synth_post_div2_masks(P_255, q255, k255, seed=20261230, try_rank2=True, rank2_trials=1500)
    print(f"  Synthesized q2_kind={masks['q2_kind']}, q1_neg_surv={masks['q1_neg_surv']}", flush=True)

    # Test on ALL x=1..1024 across 3 random HMR seeds!
    xs = np.arange(1, 1025, dtype=np.int64)
    ks, qs, dls = norm_root_m7_full(xs)
    Ds = div1_f5_dm1(qs, dls, "s")
    _, P0s, _ = div2_m7_from_D19(qs, Ds, F2=1, mux_upto=18)
    codes = np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, ks - 7)]
    Ps_exp = P0s ^ codes
    vs = qs - 128

    c = Tape(36)
    # 30 live: P(0..18), v(19..25), F(26..29) -> 6 free (30..35)
    c.reclaim(range(22, 30))
    P_w = list(range(19)); v_w = list(range(19, 26)); F_w = list(range(26, 30))
    F_sat = saturate_post_div2(c, F_w, P_w, v_w, masks)
    assert len(F_sat) == 3 and len(c.free) == 7 and c.peak <= 36
    s = c.summary()[0]
    undo = c.rev(c.ops)
    for sd in (1, 2, 3):
        sim = K.Sim(len(xs), 36, seed=sd)
        sim.set_word(P_w, P0s & ((1 << 19) - 1))
        sim.set_word(v_w, vs)
        sim.set_word(F_w, ks)
        q0 = sim.q.copy()
        sim.run(c.ops)
        assert np.array_equal(sim.get_word(P_w, True), Ps_exp), "P^CODE mismatch!"
        assert np.array_equal(sim.get_word(F_sat, False), np.minimum(ks, 7)), "F_sat mismatch!"
        exp_ang = np.where(ks == 9, np.uint64(1 << 62), np.uint64(0))
        assert np.array_equal(sim.ang, exp_ang), "S-gate phase mismatch!"
        # In standalone test (without END.unclass), initialize low_debt & scale_debt bits to 0!
        sim.bits[c.low_debt] = np.zeros(len(xs), dtype=bool)
        sim.bits[c.scale_debt] = np.zeros(len(xs), dtype=bool)
        sim.run(undo)
        assert np.array_equal(sim.q, q0), "State not restored!"
        assert not np.any(sim.sign), f"Residual signs: {np.sum(sim.sign)}"
    print(
        f"VERIFIED scale_lin (q2_kind={masks['q2_kind']}): peak={c.peak} "
        f"fwd={s[3]:.2f} rev={s[4]:.2f} TOT={s[3]+s[4]:.2f} T [3 seeds x {len(xs)} PASS]",
        flush=True,
    )


if __name__ == "__main__":
    self_test()
