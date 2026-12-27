#!/usr/bin/env python3
"""
h1_m7.py — Clean-from-source Apache-2.0 H1(m=7, k_lo=7) stage at strict cap=35!

Uses our original Zero-Pair-AND Cancellation Identity:
  Pass A (10-bit R10 = [b_neg1, Gd, U[0..6], c0] mod 1024):
    2*S11 + 2*S9 + 2 == T - t10 - sum_{j=6}^10 X_j - sum_{k=0}^4 (t_k ^ t_{9-k}) + 2  (mod 1024)
    -> b_neg1 returns to 0 identically and is freed! R = R10[1..9] holds (2*U[0..6] + S11 + S9 + 1) mod 512!
  Pass B (9-bit R = [Gd, U[0..6], c0] mod 512, C = 3 clean wires!):
    2*S11 + 2*S10 + t5 == T - sum_{j=6}^10 X_j - sum_{k=0}^4 (t_k ^ t_{10-k})          (mod 512)
    -> R holds (2*U[0..6] + 3*S11 + 2*S10 + S9 + t5 + 1) mod 512 EXACTLY!
  Gd = R[0] is pure degree-2 over T -> erased for 0 Toffolis via HMR + CZ!
  Step 1b: s-framed 4-bit cub5(T[6..10]) added into [U[0..6], c0].
  Step 2:  exact 3-bit q = Q_hi - [B3 > R_lo] added into U[7..17] (uncomputed via s-independent H5_post!).

Self-test: python h1_m7.py
"""
from __future__ import annotations

import json, os
import numpy as np
from kit import Circ, Sim, ONE
import arith as A
import bool_synth as BS


def _add_neg_masked(c: Circ, x_wires: list[int], tgt: list[int], cin_w: int, invert_cin: bool = True) -> None:
    """
    Compute tgt <- (tgt - val(x_wires) - val(cin_w)) mod 2^L, where len(x_wires) <= L = len(tgt).
    Identity: -X - b == (~X_L + 1) - b == ~X_L + (~b)  (mod 2^L), where high bits of ~X_L above len(x_wires) are ONE!
    """
    L = len(tgt)
    assert len(x_wires) <= L
    for w in x_wires:
        c.x(w)
    if invert_cin:
        c.x(cin_w)
    src = list(x_wires) + [ONE] * (L - len(x_wires))
    A.add(c, src, tgt, cin=cin_w)
    if invert_cin:
        c.x(cin_w)
    for w in x_wires:
        c.x(w)


def _toggle_br_3clean(
    c: Circ,
    in_wires: list[int],
    B3: list[int],
    br_w: int,
    progs: dict,
    prefix: str,
    dirty_pool: list[int],
) -> None:
    """
    XOR br = [B3 > R_lo(in_wires)] into br_w, assuming c.avail() >= 3!
    Computes R_lo[0..2] onto 3 clean wires (peak +3 = 35q!), computes br = MAJ(b2, ~r2, MAJ(b1, ~r1, b0 & ~r0))
    using 0 extra clean wires (1 dirty wire for inner carry), and cleanly uncomputes R_lo[0..2]!
    Wait: check computing R_lo[0], R_lo[1], R_lo[2] onto r0, r1, r2 when avail == 3:
      - r0 allocated (2 clean left), compute R_lo[0]
      - r1 allocated (1 clean left), compute R_lo[1]
      - r2 allocated (0 clean left), compute R_lo[2] (with dirty_pool!)
    Even better: compute r2 FIRST (at 2 clean left -> Rlo_pre_2/Rlo_post_2 = 4 ANDs), then r1 (at 1 clean left -> Rlo_1 = 7..12 ANDs), then r0 (at 0 clean left -> Rlo_0 = 4..10 ANDs)!
    Wait: we want the BIGGEST tree (`Rlo_1`) to have the MOST clean temps (`2` clean left!!)!
      - Allocate r1 FIRST (2 clean left!) -> emit `Rlo_1`!
      - Allocate r0 SECOND (1 clean left!) -> emit `Rlo_0`!
      - Allocate r2 THIRD (0 clean left, leaf r<=4!) -> emit `Rlo_2`!
    Now we have `r0, r1, r2` live (0 clean wires left) and `dirty_pool` (>= 11 wires!).
    Compute `br_w ^= MAJ(b2, ~r2, MAJ(b1, ~r1, b0 & ~r0))` using 2 dirty wires `d1, d2` (exact GF(2) toggle!):
      Let `c1 = b0 & ~r0`, `c2 = MAJ(b1, ~r1, c1) = (b1 & ~r1) ^ (c1 & (b1 ^ ~r1))` = `(b1 & ~r1) ^ (~(b1 ^ r1) & b0 & ~r0)`!
      Let `br = MAJ(b2, ~r2, c2) = (b2 & ~r2) ^ (c2 & (b2 ^ ~r2))`!
      With `X(r0), X(r1), X(r2)` (so `r_i` holds `~R_lo[i]`):
        - `br_w ^= (b2 & r2)`                                  (1 CCX)
        - Let `e2 = b2 ^ r2` (in-place on `r2`: `CX(b2, r2)`!)
        - We want `br_w ^= e2 & c2`:
          Toggle `d2` by `c2` using exact GF(2) dirty toggle (`CCX(e2, d2, br_w); toggle(d2 ^= c2); CCX(e2, d2, br_w); toggle(d2 ^= c2)`!):
          And inside `toggle(d2 ^= c2)`:
            `d2 ^= (b1 & r1) ^ ((b1 ^ r1) & (b0 & r0))`:
              - `CCX(b1, r1, d2)`
              - `CX(b1, r1)` (`r1` holds `b1 ^ r1`)
              - `CCX(r1, d1, d2); CCX(b0, r0, d1); CCX(r1, d1, d2); CCX(b0, r0, d1)`
              - `CX(b1, r1)`
        - `CX(b2, r2)` (restore `r2`!)
        - `X(r2); X(r1); X(r0)` (restore `r0, r1, r2`!)
      Total CCX for exact 3-bit comparator with 0 clean wires: 1 + 2 + 2*(1 + 4) = 13 CCX!
    Wait: can we use ONLY 1 clean wire for `c2` instead of dirty toggle?
      If we compute `r0, r1` -> `c2` onto 1 clean wire `t` (`live = 34 -> 35` during `c1`? No, we ALREADY wrote that above:
      compute `t = c2` using `r0, r1` + `d1` (ONLY 5 CCX!), uncompute `r0, r1` (live = 33, `2` clean!), allocate `r2` (live = 34, `1` clean!),
      `br_w ^= MAJ(b2, ~r2, t)` (1 CCX!), uncompute `r2`, uncompute `t` ->Wait: that runs `Rlo_0, Rlo_1` TWICE!
      Running `Rlo_0, Rlo_1` ONCE + 13 CCX is MUCH cheaper than running `Rlo_0, Rlo_1` TWICE!
    """
    assert c.avail() >= 3 and len(dirty_pool) >= 2
    b0, b1, b2 = B3
    d1, d2 = dirty_pool[0], dirty_pool[1]
    dp = list(dirty_pool) + [b0, b1, b2, br_w]

    # Allocate r1 (2 clean left), r0 (1 clean left), r2 (0 clean left) — biggest tree gets most clean temps!
    r1 = c.alloc(1)[0]
    BS.emit_shannon_xor(c, in_wires, r1, progs[f"Rlo_{prefix}_1"], dp)
    r0 = c.alloc(1)[0]
    BS.emit_shannon_xor(c, in_wires, r0, progs[f"Rlo_{prefix}_0"], dp + [r1])
    r2 = c.alloc(1)[0]
    BS.emit_shannon_xor(c, in_wires, r2, progs[f"Rlo_{prefix}_2"], dp + [r1, r0])

    # Now r0, r1, r2 hold R_lo[0..2]; compute br_w ^= [B3 > R_lo] with 0 extra clean wires!
    c.x(r0); c.x(r1); c.x(r2)

    def _toggle_c2_into_d2():
        c.ccx(b1, r1, d2)
        c.cx(b1, r1)
        c.ccx(r1, d1, d2)
        c.ccx(b0, r0, d1)
        c.ccx(r1, d1, d2)
        c.ccx(b0, r0, d1)
        c.cx(b1, r1)

    c.ccx(b2, r2, br_w)
    c.cx(b2, r2)
    c.ccx(r2, d2, br_w)
    _toggle_c2_into_d2()
    c.ccx(r2, d2, br_w)
    _toggle_c2_into_d2()
    c.cx(b2, r2)
    c.x(r2); c.x(r1); c.x(r0)

    # Uncompute r2, r0, r1 in reverse order!
    BS.emit_shannon_xor(c, in_wires, r2, progs[f"Rlo_{prefix}_2"], dp + [r1, r0])
    c.free_([r2])
    BS.emit_shannon_xor(c, in_wires, r0, progs[f"Rlo_{prefix}_0"], dp + [r1])
    c.free_([r0])
    BS.emit_shannon_xor(c, in_wires, r1, progs[f"Rlo_{prefix}_1"], dp)
    c.free_([r1])


def _compute_q_forward(
    c: Circ,
    in_wires: list[int],
    B3: list[int],
    progs: dict,
    prefix: str,
    dirty_pool: list[int],
) -> list[int]:
    """Allocate & compute q[0..2] = Q_hi(in_wires) - [B3 > R_lo(in_wires)] (starts at avail>=4, ends at avail>=1)."""
    q0 = c.alloc(1)[0]
    _toggle_br_3clean(c, in_wires, B3, q0, progs, prefix, dirty_pool)
    # Now q0 = br; allocate q1, q2 (avail >= 1!)
    q1, q2 = c.alloc(2)
    dp = list(dirty_pool) + list(B3) + [q0]
    BS.emit_shannon_xor(c, in_wires, q1, progs[f"Qhi_{prefix}_1"], dp + [q2])
    BS.emit_shannon_xor(c, in_wires, q2, progs[f"Qhi_{prefix}_2"], dp + [q1])
    # Allocate t (avail >= 0!) for Qhi[0]
    t = c.alloc(1)[0]
    BS.emit_shannon_xor(c, in_wires, t, progs[f"Qhi_{prefix}_0"], dp + [q1, q2])
    # Convert (q0=br, t=Qhi[0], q1=Qhi[1], q2=Qhi[2]) -> (q0, q1, q2) = Q_hi - br:
    c.x(t)   # t = ~Qhi[0]
    c.x(q1)  # q1 = ~Qhi[1]
    dw = dirty_pool[0]
    c.ccx(dw, q1, q2)
    c.ccx(q0, t, dw)
    c.ccx(dw, q1, q2)
    c.ccx(q0, t, dw)
    c.x(q1)  # q1 = Qhi[1]
    c.ccx(q0, t, q1)
    c.x(t)   # t = Qhi[0]
    c.cx(t, q0)
    # Uncompute t = Qhi[0] and free t!
    BS.emit_shannon_xor(c, in_wires, t, progs[f"Qhi_{prefix}_0"], dp + [q1, q2])
    c.free_([t])
    return [q0, q1, q2]


def _uncompute_q_reverse(
    c: Circ,
    in_wires: list[int],
    B3: list[int],
    q_wires: list[int],
    progs: dict,
    prefix: str,
    dirty_pool: list[int],
) -> None:
    """Exact inverse of _compute_q_forward using `prefix` ('post'!), freeing q_wires (avail: 1 -> 4)."""
    q0, q1, q2 = q_wires
    dp = list(dirty_pool) + list(B3) + [q0]
    t = c.alloc(1)[0]
    BS.emit_shannon_xor(c, in_wires, t, progs[f"Qhi_{prefix}_0"], dp + [q1, q2])
    # Undo (q0, q1, q2) = Qhi - br -> (q0=br, q1=Qhi[1], q2=Qhi[2])!
    c.cx(t, q0)   # q0 = br
    c.x(t)        # t = ~Qhi[0]
    c.ccx(q0, t, q1)  # q1 = Qhi[1]
    c.x(q1)       # q1 = ~Qhi[1]
    dw = dirty_pool[0]
    c.ccx(dw, q1, q2)
    c.ccx(q0, t, dw)
    c.ccx(dw, q1, q2)
    c.ccx(q0, t, dw)
    c.x(q1)       # q1 = Qhi[1]
    c.x(t)        # t = Qhi[0]
    BS.emit_shannon_xor(c, in_wires, t, progs[f"Qhi_{prefix}_0"], dp + [q1, q2])
    c.free_([t])
    # Uncompute q2 = Qhi[2], q1 = Qhi[1] and free!
    BS.emit_shannon_xor(c, in_wires, q2, progs[f"Qhi_{prefix}_2"], dp + [q1])
    BS.emit_shannon_xor(c, in_wires, q1, progs[f"Qhi_{prefix}_1"], dp + [q2])
    c.free_([q1, q2])
    # Now avail >= 3; uncompute q0 = br and free!
    _toggle_br_3clean(c, in_wires, B3, q0, progs, prefix, dirty_pool)
    c.free_([q0])


def st_h1_m7(c: Circ, U: list[int], progs: dict, dirty_pool: list[int]) -> int:
    """
    Clean-from-source H1(m=7, k_lo=7): in-place U[0..18] -> U_new = U + h_hw(T, s), returning c0!
    Strict cap=35 (enters at avail>=5, exits at avail>=4 with c0 live).
    """
    assert len(U) == 19 and c.avail() >= 5 and len(dirty_pool) >= 7
    s = U[18]
    T = U[7:18]   # 11 wires T[0..10]
    L = U[0:7]    # 7 wires U[0..6]

    # Step 0: Fold T = U[7..17] ^ s
    for w in T:
        c.cx(s, w)

    # Step 1a: Allocate b_neg1, Gd, c0 (avail: 5 -> 2)
    b_neg1, Gd, c0 = c.alloc(3)
    R10 = [b_neg1, Gd] + list(L) + [c0]  # 10 bits mod 1024

    # --- Pass A: R10 += 2*S11 + 2*S9 + 2  (mod 1024) [avail = 2] ---
    # Exact identity: 2*S11 + 2*S9 + 2 == T[0..9] - t10 - sum_{j=6}^10 X_j - sum_{k=0}^4 (t_k ^ t_{9-k}) + 2 (mod 1024)
    c.x(b_neg1)  # +1 (combined with cin=~t10 -> +2 - t10!)
    c.x(T[10])
    A.add(c, T[0:10], R10, cin=T[10])
    c.x(T[10])
    # j = 10: subtract X_10 = [t1^t10 .. t9^t10] (cin = ONE -> -X_10)
    for i in range(1, 10):
        c.cx(T[10], T[i])
    for i in range(1, 10):
        c.x(T[i])
    A.add(c, T[1:10] + [ONE], R10, cin=ONE)
    for i in range(1, 10):
        c.x(T[i])
    for i in range(1, 10):
        c.cx(T[10], T[i])
    # j = 9, 8, 7, 6: subtract X_j + (t_{9-j} ^ t_j)
    for j in (9, 8, 7, 6):
        lo = 11 - j
        k_s9 = 9 - j
        for i in range(lo, j):
            c.cx(T[j], T[i])
        c.cx(T[j], T[k_s9])
        _add_neg_masked(c, T[lo:j], R10, T[k_s9], invert_cin=True)
        c.cx(T[j], T[k_s9])
        for i in range(lo, j):
            c.cx(T[j], T[i])
    # Subtract remaining S9 term (t4 ^ t5): R10 <- ~(~R10 + (t4 ^ t5))
    c.cx(T[5], T[4])
    for w in R10:
        c.x(w)
    A.add(c, [None] * 10, R10, cin=T[4])
    for w in R10:
        c.x(w)
    c.cx(T[5], T[4])

    # b_neg1 == 0 identically! Free b_neg1 (avail: 2 -> 3)!
    c.free_([b_neg1])
    R = [Gd] + list(L) + [c0]  # 9 bits mod 512, holds (2*U[0..6] + S11 + S9 + 1) mod 512

    # --- Pass B: R += 2*S11 + 2*S10 + t5  (mod 512) [avail = 3] ---
    A.add(c, T[0:9], R)
    for j in (10, 9, 8, 7, 6):
        lo = 11 - j
        k_s10 = 10 - j
        for i in range(lo, j):
            c.cx(T[j], T[i])
        c.cx(T[j], T[k_s10])
        _add_neg_masked(c, T[lo:j], R, T[k_s10], invert_cin=True)
        c.cx(T[j], T[k_s10])
        for i in range(lo, j):
            c.cx(T[j], T[i])

    # Erase degree-2 Gd = R[0] for 0 Toffolis via HMR + CZ!
    # Explicit undo block recreates Gd in ONLY 6 CCXs by factoring pairs with i+j in {9, 11}!
    bid_gd = c.begin_block()
    m_gd = c.hmr(Gd)
    c.neg(cond=m_gd)
    c.z(T[5], cond=m_gd)
    c.z(T[6], cond=m_gd)
    for j in range(11):
        for i in range(j):
            if i + j in (9, 11):
                c.cz(T[i], T[j], cond=m_gd)
    c.end_block(bid_gd)
    save_ops = c.ops
    c.ops = []
    # Undo of Gd erase: recreate Gd = 1 ^ t5 ^ t6 ^ XOR_{i+j in {9,11}} (t_i & t_j) in 6 CCXs!
    c.x(Gd)
    c.cx(T[5], Gd)
    c.cx(T[6], Gd)
    for p_hi, a_lo, b_lo in ((9, 0, 2), (8, 1, 3), (7, 2, 4), (6, 3, 5)):
        c.cx(T[a_lo], T[b_lo])
        c.ccx(T[p_hi], T[b_lo], Gd)
        c.cx(T[a_lo], T[b_lo])
    c.ccx(T[4], T[5], Gd)
    c.ccx(T[1], T[10], Gd)
    c.blocks[bid_gd] = c.ops
    c.ops = save_ops
    c.free_([Gd])  # avail: 3 -> 4!

    # --- Step 1b: s-framed 4-bit cub5(T[6..10]) via 2+2 split (avail >= 2 throughout!) ---
    T_cub = T[6:11]
    dp_cub = list(dirty_pool) + list(L) + [c0, s] + T[0:6]
    Lc = list(L) + [c0]
    c.x(s)  # frame(~s, tgt): s=0 -> +cub5, s=1 -> -cub5
    c01 = []
    for b in (0, 1):
        wb = c.alloc(1)[0]
        BS.emit_shannon_xor(c, T_cub, wb, progs[f"cub5_{b}"], dp_cub + c01)
        c01.append(wb)
    A.fadd(c, s, c01 + [None] * 6, Lc)
    for b in (1, 0):
        BS.emit_shannon_xor(c, T_cub, c01[b], progs[f"cub5_{b}"], dp_cub + c01[:b])
        c.free_([c01[b]])
    c23 = []
    for b in (2, 3):
        wb = c.alloc(1)[0]
        BS.emit_shannon_xor(c, T_cub, wb, progs[f"cub5_{b}"], dp_cub + c23)
        c23.append(wb)
    A.fadd(c, s, c23 + [None] * 4, Lc[2:8])
    for b in (1, 0):
        BS.emit_shannon_xor(c, T_cub, c23[b], progs[f"cub5_{b+2}"], dp_cub + c23[:b])
        c.free_([c23[b]])
    c.x(s)

    # --- Step 2: 3-bit q_pre -> unfold T -> U[7..17] += c0 + 2*q -> uncompute q_post ---
    T5 = T[6:11]
    B3 = [U[5], U[6], c0]
    dp_q = list(dirty_pool) + U[0:5] + T[0:6]
    q_w = _compute_q_forward(c, T5 + [s], B3, progs, "pre", dp_q)  # avail: 4 -> 1
    for w in T:
        c.cx(s, w)

    # Add c0 + 2*q into U[7..17] (11 wires) at avail = 1 using 1 clean wire cy + 7 dirty wires D[0..6]!
    # 1. cy = c0 & U[7]; U[7] ^= c0 (now cy is carry into U[8..17]!)
    cy = c.alloc(1)[0]
    c.and_compute(c0, U[7], cy)
    c.cx(c0, U[7])
    # 2. U[8..17] += (q[0..2] + 8*D[0..6]) + cy via 0-ancilla Mode B Cuccaro!
    D7 = list(dirty_pool[:7])
    A.add_cuccaro_zero_anc(c, [q_w[0], q_w[1], q_w[2]] + D7, U[8:18], cin=cy)
    # 3. Erase cy = c0 & ~U_new[7] via ANDE (0 Tof! cy returns to 0!)
    c.x(U[7])
    c.and_erase(c0, U[7], cy, free=False)
    c.x(U[7])
    # 4. Subtract D[0..6] from U[11..17] (7 wires) using cy (= 0!) as cin in 0-ancilla Mode B Cuccaro!
    for w in U[11:18]:
        c.x(w)
    A.add_cuccaro_zero_anc(c, D7, U[11:18], cin=cy)
    for w in U[11:18]:
        c.x(w)
    c.free_([cy])  # avail back to 1!

    # Fold T5 = U[13..17]^s, uncompute q via s-independent H5_post(T5), unfold T5!
    for w in T5:
        c.cx(s, w)
    _uncompute_q_reverse(c, T5, B3, q_w, progs, "post", dp_q + [s])  # avail: 1 -> 4
    for w in T5:
        c.cx(s, w)

    return c0


def _self_test():
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "progs_m7.json")) as f:
        data = json.load(f)
    progs = data["progs"]

    # Reference H1(m=7, k_lo=7)
    T11 = np.arange(1 << 11, dtype=np.int64)
    S11 = np.zeros(1 << 11, dtype=np.int64)
    for i in range(6, 11): S11 += ((T11 >> i) & 1) << (2 * i - 12)
    S10 = np.zeros(1 << 11, dtype=np.int64)
    S9  = np.zeros(1 << 11, dtype=np.int64)
    for j in range(11):
        tj = (T11 >> j) & 1
        for i in range(j):
            ti = (T11 >> i) & 1
            if i + j >= 11: S11 += (ti & tj) << (i + j - 11)
            elif i + j == 10: S10 += (ti & tj)
            elif i + j == 9: S9 += (ti & tj)
    hq = (3 * S11 + 2 * S10 + 1 * S9 + ((T11 >> 5) & 1) + 1) >> 1
    cub5 = np.array(data["cub5"], dtype=np.int64)
    h_hw = np.stack([hq + cub5[T11 >> 6], np.maximum(hq - cub5[T11 >> 6], 0)], axis=0)

    rng = np.random.default_rng(2026)
    U_vals = np.unique(np.concatenate([
        np.arange(-262140, -261500, dtype=np.int64),
        np.arange(-500, 500, dtype=np.int64),
        np.arange(260000, 260616, dtype=np.int64),
        rng.integers(-262140, 260616, 4096, dtype=np.int64),
    ]))
    s_ref = (U_vals < 0).astype(np.int64)
    T_ref = np.where(s_ref == 0, U_vals, ~U_vals)
    U_new_ref = U_vals + h_hw[s_ref, T_ref >> 7]
    c0_ref = ((U_new_ref >> 7) - (U_vals >> 7)) & 1

    # Build Circ at strict cap = 35 with 30 fixed wires (19 U + 11 dirty = 30 -> avail = 5!)
    c = Circ(n_fixed=30, cap=35)
    U_w = list(range(19))
    dirty = list(range(19, 30))
    c.tag("H1_FWD")
    c0_w = st_h1_m7(c, U_w, progs, dirty)
    fwd = list(c.ops)
    c.tag("H1_UNDO")
    c.ops.extend(Circ.mirror_blocks(fwd, c.blocks))

    sim = Sim(len(U_vals), c.next, seed=77)
    sim.set_word(U_w, U_vals)
    d_init = rng.integers(0, 1 << 11, len(U_vals), dtype=np.int64)
    sim.set_word(dirty, d_init)
    sim.run(fwd)

    U_got = sim.get_word(U_w, signed=True)
    c0_got = sim.q[c0_w].astype(np.int64)
    assert np.array_equal(U_got, U_new_ref), f"U_new mismatch! bad={int(np.sum(U_got != U_new_ref))}, max={np.max(np.abs(U_got - U_new_ref))}"
    assert np.array_equal(c0_got, c0_ref), f"c0 mismatch! bad={int(np.sum(c0_got != c0_ref))}"
    assert np.array_equal(sim.get_word(dirty), d_init), "dirty corrupted at H1_FWD!"
    for q in range(30, c.next):
        if q != c0_w:
            assert not sim.q[q].any(), f"dirty ancilla q{q} after H1_FWD!"

    sim.run(c.ops, start=len(fwd))
    assert np.array_equal(sim.get_word(U_w, signed=True), U_vals), "U not restored after H1_UNDO!"
    assert np.array_equal(sim.get_word(dirty), d_init), "dirty corrupted after H1_UNDO!"
    for q in range(30, c.next):
        assert not sim.q[q].any(), f"dirty ancilla q{q} after H1_UNDO!"
    assert not sim.sign.any(), "phase sign error after H1_UNDO!"

    print(f"H1(m=7, k_lo=7) PASSED ({len(U_vals)} inputs)! peak={c.peak}q (cap=35), "
          f"total_tof={c.toffolis_exp():.1f}, stages={c.stage_counts()}, peaks={c.stage_peaks}", flush=True)


if __name__ == "__main__":
    _self_test()
