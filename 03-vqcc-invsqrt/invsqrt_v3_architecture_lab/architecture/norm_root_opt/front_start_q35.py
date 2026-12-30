# SPDX-License-Identifier: Apache-2.0
# Modified for the December 2026 VQCC Q = 35 NORM + ROOT + CENTRE front-start architecture.
# Derived from the normalization primitives credited in NOTICE (Apache-2.0).
"""Drop-in Q = 35 (m = 7) NORM + ROOT + CENTRE front-start module.

Runs natively on `Tape(35)` WITH `c.rare = [4 <= x <= 15]` transported (peak = 35Q!)
OR without `c.rare` transport (`transport_rare=False`, ROOT + CENTRE peak = 34Q!).

Ready for direct integration into Q = 35, m = 7 `U19_B` + `DIV1_hyb` champions:
  - Forward NORM  : 52.00 T, peak 35Q (+ 1 direct -T gate = 0.25 T)
  - Reverse NORM  : 43.00 T, peak 29Q (1-product U5 = [f0, f1, f2, f3, f1 & f2], route F_0_2,
                    2 aux witnesses A0/A1, 0 postponed switches, 11-term Clifford erasure of q_odd,
                    exact c.fold_e_phase = f3 ^ (f0 & f1 & f2) at 0.00 T)
  - ROOT (nocp)   : 35.00 fwd + 35.00 rev = 70.00 T, peak 34Q (with c.rare) / 33Q (no rare)
  - CENTRE (nocp) :  9.00 fwd +  9.00 rev = 18.00 T, peak 35Q (with c.rare) / 34Q (no rare)
  - TOTAL (arith) : 183.00 T (+ 0.25 T direct T = 183.25 T; +0.25 T vs Q = 36 skip,
                    saving -1.00 T in FOLD_K fwd via c.rare transport & avoiding ALL
                    Cuccaro/narrow-adder penalties in ROOT + CENTRE at Q = 35!)
"""
from __future__ import annotations

import sys
from pathlib import Path

SKIP_ROOT = Path(__file__).resolve().parent.parent / "council58" / "skip"
for _p in (str(SKIP_ROOT), str(SKIP_ROOT / "vendor")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import norm_root as _nr  # noqa: E402
from front_start_q36 import add_gidney_nocp, st_root, st_centre  # noqa: E402

NET11 = _nr.NET11
NET10 = _nr.NET10
SMALL_N = _nr.SMALL_N


def _erase_excess_P_q35(c, P: list[int | None], transport_rare: bool = True) -> list[int]:
    """Convert unary thresholds P[1..9] to 4-bit binary scale F = [f0, f1, f2, f3].

    When `transport_rare=True`, swaps `P[9] = [4 <= x <= 15]` onto `c.rare = c.free[0]`
    (wire `34` on `Tape(35)`, wire `35` on `Tape(36)`) so `FOLD_K fwd` costs `0.00 T`.
    When `transport_rare=False`, erases `P[9] = f3 & f0` in `0.00 T` and sets `c.rare = None`.
    """
    for j in range(2, 10):
        c.cx(P[j], P[1])
    c.cx(P[4], P[2])
    c.cx(P[6], P[2])
    c.cx(P[8], P[2])
    c.cx(P[8], P[4])
    f0, f1, f2, f3 = P[1], P[2], P[4], P[8]

    if transport_rare:
        c.rare = max(c.free)
        c.reclaim([c.rare])
        c.swap(P[9], c.rare)
        c.free_([P[9]])
    else:
        c.rare = None
        c.and_erase(f3, f0, P[9])

    # P[6] = f3 ^ (f2 & f1) -> strip f3 so P[6] holds t21 = f2 & f1
    c.cx(f3, P[6])
    # Erase P[7] = f3 ^ (t21 & f0) (0 Tof)
    c.cx(f3, P[7])
    c.and_erase(P[6], f0, P[7])

    # Erase P[3] = f3 ^ f2 ^ (~f2 & f1 & f0) (0 Tof)
    c.cx(f3, P[3])
    c.cx(f2, P[3])
    c.cx(P[6], f1)
    c.and_erase(f1, f0, P[3])
    c.cx(P[6], f1)

    # Erase P[5] = f3 ^ t21 ^ (f0 & (f2 ^ t21)) (0 Tof)
    c.cx(f3, P[5])
    c.cx(P[6], P[5])
    c.cx(P[6], f2)
    c.and_erase(f2, f0, P[5])
    c.cx(P[6], f2)

    # Erase P[6] = f2 & f1 (0 Tof)
    c.and_erase(f2, f1, P[6])
    return [f0, f1, f2, f3]


# Flipped rev_all U5 route F_0_2 (17 switches per lane, all masks in span(U5) on k = 0..9).
_U5_ROUTE_F02 = (
    (0, 4, (2,)),
    (2, 6, (1, 2)),
    (0, 8, (0, 2, 3)),
    (2, 10, (0, 1, 2, 3, 4)),
    (0, 2, (0, 1)),
    (4, 6, (0, 1)),
    (8, 10, (0, 1)),
    (1, 3, (1,)),
    (5, 7, (1, 4)),
    (1, 5, (1, 2)),
    (3, 7, (0, 2)),
    (1, 9, (0, 1, 2, 3, 4)),
    (9, 2, (0,)),
    (7, 4, (0,)),
    (5, 6, (0,)),
    (3, 8, (0,)),
    (1, 10, (0,)),
)
_U5_REC_EVEN = {3, 6}
_U5_REC_ODD = {3, 6, 7, 9, 11, 16}


def st_norm_q35(c, X: list[int], transport_rare: bool = True) -> list[int]:
    """Normalize 22-bit X in place on Tape(35) (or Tape(36)) using 52.00-T fwd + 43.00-T U5 rev.

    Returns 4-bit binary scale register F = [f0, f1, f2, f3] (k in 0..9, x=1,2,3 -> SMALL_N at k=8).
    Peak live qubits: 35Q forward, 29Q reverse.
    """
    bid = c.begin_block()

    P = [None] + c.alloc(10)
    top = X[2:22]
    for w in top:
        c.x(w)

    # p1free: x21 & x20 == 0 on [1, 3133452] -> P[1] = ~x21 & ~x20 = 1 ^ x21 ^ x20 (0 Tof)
    c.cx(X[21], P[1])
    c.cx(X[20], P[1])
    c.x(P[1])

    Lodd = c.alloc(1)[0]
    c.x(Lodd)
    c.cx(X[21], Lodd)
    c.cx(Lodd, X[21])

    t2 = None
    for j in range(2, 11):
        a, b = X[23 - 2 * j], X[22 - 2 * j]
        q = c.and_compute(P[j - 1], a)
        c.and_compute(q, b, P[j])
        if j == 10:
            c.x(X[0])
            t2 = c.and_compute(P[10], X[0])
            c.x(X[0])
            # Combined 1/8-turn phase for [16 <= x < 64] ^ [4 <= x <= 7] ^ [x == 2]
            c.cx(P[8], q)
            c.cx(P[9], q)
            c.cx(P[10], q)
            c.cx(t2, q)
            c.x(q)
            c.zp(q, -(1 << 61))
            c.x(q)
            c.cx(t2, q)
            c.cx(P[10], q)
            c.cx(P[9], q)
            c.cx(P[8], q)
        c.cx(P[j - 1], Lodd)
        c.cx(q, Lodd)
        c.cx(P[j - 1], a)
        c.cx(q, a)
        c.cx(P[j], q)
        c.cx(P[j], P[j - 1])
        c.x(Lodd)
        c.and_erase(P[j - 1], Lodd, q)
        c.x(Lodd)
        c.cx(P[j], P[j - 1])

    # Clear P[9] when x <= 3 so x = 1, 2, 3 shift by k = 8
    c.cx(P[10], P[9])

    for w in top:
        c.x(w)

    # Pruned zero-supported butterfly shift (17 even + 15 odd = 32 CSWAPs; peak 35Q)
    s = c.alloc(1)[0]

    def sel(terms):
        for t in terms:
            if t == 0:
                c.x(s)
            else:
                c.cx(P[t], s)

    for _, a, b, terms in NET11:
        sel(terms)
        c.cswap(s, X[2 * a], X[2 * b])
        sel(terms)
    for _, a, b, terms in NET10:
        sel(terms)
        c.cswap(s, X[2 * a + 1], X[2 * b + 1])
        sel(terms)

    c.cx(Lodd, X[21])
    c.cx(X[21], Lodd)
    c.free_([s, Lodd])

    # Inject SMALL_N replacements for x = 1, 2, 3 (currently X = x << 16)
    c.x(X[17])
    t1 = c.and_compute(P[10], X[17])
    c.x(X[17])
    c.z(P[10])
    c.z(t1)
    n1, n2, n3 = SMALL_N
    d1, d2, d3 = n1 ^ (1 << 16), n2 ^ (2 << 16), n3 ^ (3 << 16)
    for bit in range(22):
        if (d3 >> bit) & 1:
            c.cx(P[10], X[bit])
        if ((d1 ^ d3) >> bit) & 1:
            c.cx(t1, X[bit])
        if ((d2 ^ d3) >> bit) & 1:
            c.cx(t2, X[bit])

    c.and_erase(P[10], X[1], t2)
    c.cx(X[1], X[2])
    c.and_erase(P[10], X[2], t1)
    c.cx(X[1], X[2])
    c.and_erase(P[8], X[0], P[10])

    F = _erase_excess_P_q35(c, P[:10], transport_rare=transport_rare)
    c.end_block(bid)

    # Reverse NORM block (1-product U5 F_0_2, 43.00 T, 29Q peak!)
    save_ops = c.ops
    if transport_rare:
        c.free_([c.rare])
        c.free.insert(0, c.free.pop())
    pool = c.free.copy()
    c.ops = []
    f0, f1, f2, f3 = F

    # Undo SMALL_N -> x << 18 and map x = 1, 2, 3 to inverse shift class k = 9
    p10 = c.and_compute(f3, X[0])
    t2_u = c.and_compute(p10, X[1])
    c.cx(X[1], X[2])
    t1_u = c.and_compute(p10, X[2])
    c.cx(X[1], X[2])
    u1, u2, u3 = n1 ^ (1 << 18), n2 ^ (2 << 18), n3 ^ (3 << 18)
    for bit in range(22):
        if (u3 >> bit) & 1:
            c.cx(p10, X[bit])
        if ((u1 ^ u3) >> bit) & 1:
            c.cx(t1_u, X[bit])
        if ((u2 ^ u3) >> bit) & 1:
            c.cx(t2_u, X[bit])
    c.x(X[19])
    c.and_erase(p10, X[19], t1_u)
    c.x(X[19])
    c.x(X[18])
    c.and_erase(p10, X[18], t2_u)
    c.x(X[18])

    c.cx(p10, f0)
    c.x(X[20])
    c.x(X[21])
    c.and_erase(X[20], X[21], p10)
    c.x(X[21])
    c.x(X[20])

    # 1-product U5 = [f0, f1, f2, f3, f1 & f2] (1.00 T) + exact 0.00-T fold_e_phase
    U = [f0, f1, f2, f3, c.and_compute(f1, f2)]
    c.fold_e_phase = c.bit()
    c.z(f3, c.fold_e_phase)
    c.cz(f0, U[4], c.fold_e_phase)

    aux = {"A0": c.alloc()[0], "A1": c.alloc()[0]}

    def switch_u5(lane, a, b, q_ctrl, rec_wire):
        y = X[2 * a + lane]
        if rec_wire is not None:
            c.cx(y, rec_wire)
        c.cswap(q_ctrl, y, X[2 * b + lane])
        if rec_wire is not None:
            c.cx(y, rec_wire)

    for lane, rec_set, rec_key in ((0, _U5_REC_EVEN, "A0"), (1, _U5_REC_ODD, "A1")):
        rw = aux[rec_key]
        for i in range(16, -1, -1):
            a, b, indices = _U5_ROUTE_F02[i]
            q_ctrl = U[indices[0]]
            for j in indices[1:]:
                c.cx(U[j], q_ctrl)
            switch_u5(lane, a, b, q_ctrl, rw if i in rec_set else None)
            for j in indices[1:]:
                c.cx(U[j], q_ctrl)

    # 6-CNOT linear transform: U -> [q_odd ^ P1, P2, P4, P8, P6]
    c.cx(U[1], U[0])
    c.cx(U[4], U[1])
    c.cx(U[2], U[1])
    c.cx(U[3], U[1])
    c.cx(U[3], U[2])
    c.cx(U[3], U[4])
    q = {"odd": U[0], "2": U[1], "4": U[2], "8": U[3], "6": U[4]}
    c.xor(q["odd"], "1", X[20], X[21])
    q["1"] = c.alloc()[0]
    c.xor(q["1"], "1", X[20], X[21])

    # Erase q_odd = P3 ^ P5 ^ P7 ^ P9 in 0.00 T (11-term Clifford identity)
    m_odd = c.hmr(q["odd"])
    for w in (q["2"], q["4"], q["6"], q["8"], aux["A0"], aux["A1"]):
        c.z(w, m_odd)
    c.cz(q["1"], X[0], m_odd)
    c.cz(q["1"], X[3], m_odd)
    c.cz(q["2"], X[0], m_odd)
    c.cz(X[3], aux["A0"], m_odd)
    c.cz(aux["A0"], aux["A1"], m_odd)
    c.free_([q["odd"]])

    # Erase A0 (6 CZs, 0.00 T) and A1 (5 CZs, 0.00 T)
    m_a0 = c.hmr(aux["A0"])
    for p_w, x_w in (
        (q["1"], X[0]),
        (q["2"], X[0]),
        (q["2"], X[16]),
        (q["4"], X[12]),
        (q["6"], X[8]),
        (q["8"], X[4]),
    ):
        c.cz(p_w, x_w, m_a0)
    c.free_([aux["A0"]])

    m_a1 = c.hmr(aux["A1"])
    for p_w, x_w in (
        (q["1"], X[3]),
        (q["2"], X[17]),
        (q["4"], X[13]),
        (q["6"], X[9]),
        (q["8"], X[5]),
    ):
        c.cz(p_w, x_w, m_a1)
    c.free_([aux["A1"]])

    # Erase P8, P6, P4 via exact double-step C^4Z (1.50 T each) and P2 via CCZ (0.50 T)
    t1, t2 = c.alloc(2)
    for tgt_k, prev_k, (b0, b1, b2, b3) in (
        ("8", "6", (6, 7, 8, 9)),
        ("6", "4", (10, 11, 12, 13)),
        ("4", "2", (14, 15, 16, 17)),
    ):
        m = c.hmr(q[tgt_k])
        c.x(X[b0])
        c.x(X[b1])
        c.x(X[b2])
        c.x(X[b3])
        c.cand_compute(X[b0], X[b1], t1, m)
        c.cand_compute(X[b2], X[b3], t2, m)
        c.ccz(q[prev_k], t1, t2, m)
        c.cand_erase(X[b2], X[b3], t2, m)
        c.cand_erase(X[b0], X[b1], t1, m)
        c.x(X[b3])
        c.x(X[b2])
        c.x(X[b1])
        c.x(X[b0])
        c.free_([q[tgt_k]])
    c.free_([t1, t2])

    h = c.hmr(q["2"])
    c.x(X[18])
    c.x(X[19])
    c.ccz(q["1"], X[18], X[19], h)
    c.x(X[19])
    c.x(X[18])
    c.xor(q["1"], "1", X[20], X[21])
    c.free_([q["1"], q["2"]])

    c.blocks[bid] = c.ops
    c.ops = save_ops
    c.reclaim(F)
    expected = pool[:-6] + [pool[j] for j in (-1, -6, -5, -2, -3, -4)]
    assert sorted(expected) == sorted(c.free)
    c.free[:] = expected
    if transport_rare:
        c.reclaim([c.rare])
        assert c.rare not in c.free
    return F


def front_start(c, m: int = 7, transport_rare: bool = True):
    """Run Q = 35 NORM (U5 rev) + nocp ROOT + nocp CENTRE on wires 0..21; return (F, delta, v)."""
    X = list(range(22))
    c.tag("NORM")
    F = st_norm_q35(c, X, transport_rare=transport_rare)
    c.tag("ROOT")
    st_root(c, X, m, direct_top_j0=True)
    c.tag("CENTRE")
    st_centre(c, X, m, direct_top=True)
    return F, X[: 22 - m], X[22 - m :]
