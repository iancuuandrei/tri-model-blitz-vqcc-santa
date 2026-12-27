#!/usr/bin/env python3
"""
main_bm_m7.py — Clean-from-source Apache-2.0 MAIN(BM, m=7, bt=5 lvl1) stage at strict cap=35!
ZERO f3 parking (4 F wires live all the way!):
  - Enters at live = 31 (4 F + 7 v + 19 U_new + 1 c0, avail = 4).
  - Stage 1 (BM_init): 9-bit R_top[0..8] mod 512 (3 new wires -> live=34) + 1 wire sig (live=35):
      -24*d, row 23 (+-4*d), row 22 (+-2*d), row 21 (+-1*d), in-place flip_21_20 (sig: s21 -> sig[20])!
  - Stage 2 (Rows 20 & 19): 0-ancilla Cuccaro + immediate retirement of sig[20], sig[19] (live: 35 -> 33, C=2!).
  - Stage 3 (Rows 18..8): 11 exact rows at C=2 clean wires (narrow_fwd + narrow_undo_dp(CCZ)!).
  - Stage 4 (Tail rows 7..0): st_div_line(..., m=7, a=-1, sched=[0,0,0,1,2,3,4,5], x2=0) -> bt=5 lvl1, 1 temp f1_w freed!
  - Stage 5 (Peak-35 cascade): interleaved w[24..20] rebuild & v7[6..1] retire -> live = 32 (+ w25=1 -> live = 33, cap=2 END!).

Self-test: python main_bm_m7.py
"""
from __future__ import annotations

import json, os
import numpy as np
from kit import Circ, Sim, ONE
import arith as A
import bool_synth as BS
import div_stages as DS


def st_main_bm_m7(
    c: Circ,
    U: list[int],
    v: list[int],
    progs: dict,
    dirty_pool: list[int],
    bt: int = 5,
) -> tuple[list[int], int]:
    """
    Emit MAIN(BM, m=7) + Peak-35 cascade from U[0..18] (signed U_new) and v[0..6] (d = 256 + 2*v + 1).
    Enters at avail >= 4 (live = 31 @ cap=35).
    Returns (word[0..25], rem0), where word[25] == 1, v[1..6] have been retired, and live == 33 (avail == 2 @ cap=35)!
    """
    assert len(U) == 19 and len(v) == 7 and c.avail() >= 4 and len(dirty_pool) >= 4
    dsrc = [ONE] + list(v) + [ONE]  # 9 bits

    # --- Stage 1: BM_init on 9-bit R_top[0..8] mod 512 ---
    r6, r7, r8 = c.alloc(3)  # live: 31 -> 34 (avail = 1)
    for w in (r6, r7, r8):
        c.cx(U[18], w)
    R9 = list(U[13:19]) + [r6, r7, r8]  # 9 wires holding z_hi mod 512

    # Subtract 24*d = 16*d + 8*d mod 512 (avail = 1 -> 0-ancilla Mode A Cuccaro!)
    for w in R9[4:9]:
        c.x(w)
    A.add(c, [ONE, v[0], v[1], v[2], v[3]], R9[4:9])
    for w in R9[4:9]:
        c.x(w)
    for w in R9[3:9]:
        c.x(w)
    A.add(c, [ONE, v[0], v[1], v[2], v[3], v[4]], R9[3:9])
    for w in R9[3:9]:
        c.x(w)

    sig = c.alloc(1)[0]  # live: 34 -> 35 (avail = 0!)
    dp_bm = list(dirty_pool) + list(U[0:13])

    # Row 23: +-4*d mod 512 on R9[2:9] (7 bits)
    BS.emit_shannon_xor(c, list(v) + [R9[8]], sig, progs["s23_bef"], dp_bm)
    A.fadd(c, sig, [ONE, v[0], v[1], v[2], v[3], v[4], v[5]], R9[2:9])
    BS.emit_shannon_xor(c, list(v) + [R9[8]], sig, progs["s23_aft"], dp_bm)

    # Row 22: +-2*d mod 512 on R9[1:9] (8 bits)
    BS.emit_shannon_xor(c, list(v) + [R9[8]], sig, progs["s22_bef"], dp_bm)
    A.fadd(c, sig, [ONE, v[0], v[1], v[2], v[3], v[4], v[5], v[6]], R9[1:9])
    BS.emit_shannon_xor(c, list(v) + [R9[8]], sig, progs["s22_aft"], dp_bm)

    # Row 21: +-1*d mod 512 on R9[0:9] (9 bits) + in-place flip s21 -> sig[20]!
    BS.emit_shannon_xor(c, list(v) + [R9[8]], sig, progs["s21_bef"], dp_bm)
    A.fadd(c, sig, dsrc, R9[0:9])
    BS.emit_shannon_xor(c, list(v) + [R9[8]], sig, progs["flip_21_20"], dp_bm)

    # --- Stage 2: Rows 20 & 19 with immediate retirement of sig[20], sig[19] (live: 35 -> 33!) ---
    win = [U[12]] + list(R9)  # 10 wires
    A.fadd(c, sig, dsrc + [None], win)
    # Uncompute sig (= sig[20]) from (v[0..6], win[9]=sig[19]) and free!
    BS.emit_shannon_xor(c, list(v) + [win[9]], sig, progs["ret_sig20"], list(dirty_pool) + list(U[0:12]))
    c.free_([sig])  # live: 35 -> 34 (avail = 1!)

    sig19 = win[9]
    win = [U[11]] + win[0:9]  # 10 wires
    A.fadd(c, sig19, dsrc + [None], win)
    # Uncompute sig19 from (v[0..6], win[9]=sig[18]) and free!
    BS.emit_shannon_xor(c, list(v) + [win[9]], sig19, progs["ret_sig19"], list(dirty_pool) + list(U[0:11]))
    c.free_([sig19])  # live: 34 -> 33 (avail = 2!!)

    # --- Stage 3: Exact rows 18 down to 8 (11 rows at C = 2 clean wires!) ---
    digits: dict[int, int] = {}
    for b in range(18, 7, -1):
        sig_b = win[9]
        digits[b] = sig_b  # ~w[b + 1]
        win = [U[b - 8]] + win[0:9]
        A.fadd(c, sig_b, dsrc + [None], win)

    # --- Stage 4: Line-tail rows 7 down to 0 (bt=5 -> lvl1, 1 temp f1_w freed -> live stays 33!) ---
    if bt == 5:
        sched = [0, 0, 0, 1, 2, 3, 4, 5]
    elif bt == 4:
        sched = [0, 0, 0, 0, 1, 2, 3, 4]
    else:
        raise ValueError(f"Unsupported bt={bt}")
    R_tail = {i: win[i] for i in range(10)}
    dig_t, ord_t, u_t = DS.st_div_line(c, R_tail, list(v), m=7, a=-1, sched=sched, x2=0, lazy_lo=0)
    # Map tail digits: dig_t[-1]=sig[7], ..., dig_t[-8]=sig[0], dig_t["fin"]=fin!
    for k_t in range(1, 9):
        digits[8 - k_t] = dig_t[-k_t]
    fin_w = dig_t["fin"]
    known_t = set(dig_t.values())
    rem_wires = [w for w in u_t if w not in known_t]
    assert len(rem_wires) == 1, f"Expected 1 leftover wire, got {len(rem_wires)}"
    rem0 = rem_wires[0]

    # Build w[0..19]: w[0] = ~fin, w[j] = ~sig[j-1] for j = 1..19!
    w_lo = [fin_w] + [digits[j - 1] for j in range(1, 20)]
    for wq in w_lo:
        c.x(wq)

    # --- Stage 5: Peak-35 interleaved w[24..20] rebuild & v[6..1] cascade retire! ---
    # Live = 33 (avail = 2): dirty pool for Shannon trees includes dirty_pool + w_lo[0..16] + [rem0]!
    dp_cas = list(dirty_pool) + w_lo[0:17] + [rem0]

    w24 = c.alloc(1)[0]  # live 34 (avail 1)
    BS.emit_shannon_xor(c, list(v) + [w_lo[19]], w24, progs["w24"], dp_cas)

    w23 = c.alloc(1)[0]  # live 35 (avail 0)
    BS.emit_shannon_xor(c, list(v) + [w_lo[19]], w23, progs["w23"], dp_cas + [w24])

    # Retire v[6] from (v[0..5], w23, w24) -> live 34!
    BS.emit_shannon_xor(c, list(v[0:6]) + [w23, w24], v[6], progs["v6_ret"], dp_cas + [w_lo[19]])
    c.free_([v[6]])

    w22 = c.alloc(1)[0]  # live 35
    BS.emit_shannon_xor(c, list(v[0:6]) + [w23, w24, w_lo[19]], w22, progs["w22"], dp_cas)

    # Retire v[5] from (v[0..4], w22, w23, w24) -> live 34!
    BS.emit_shannon_xor(c, list(v[0:5]) + [w22, w23, w24], v[5], progs["v5_ret"], dp_cas + [w_lo[19]])
    c.free_([v[5]])

    w21 = c.alloc(1)[0]  # live 35
    BS.emit_shannon_xor(c, list(v[0:5]) + [w22, w23, w24, w_lo[19]], w21, progs["w21"], dp_cas)

    # Retire v[4] from (v[0..3], w21, w22, w23, w24) -> live 34!
    BS.emit_shannon_xor(c, list(v[0:4]) + [w21, w22, w23, w24], v[4], progs["v4_ret"], dp_cas + [w_lo[19]])
    c.free_([v[4]])

    w20 = c.alloc(1)[0]  # live 35
    BS.emit_shannon_xor(c, list(v[0:4]) + [w21, w22, w23, w24, w_lo[19]], w20, progs["w20"], dp_cas)

    # Retire v[3] from (v[0..2], w19..24) -> live 34!
    BS.emit_shannon_xor(c, list(v[0:3]) + [w_lo[19], w20, w21, w22, w23, w24], v[3], progs["v3_ret"], dp_cas)
    c.free_([v[3]])

    # Retire v[2] from (v[0..1], w18..24) -> live 33!
    BS.emit_shannon_xor(c, list(v[0:2]) + [w_lo[18], w_lo[19], w20, w21, w22, w23, w24], v[2], progs["v2_ret"], dp_cas)
    c.free_([v[2]])

    # Retire v[1] from (v[0], w17..24) -> live 32!
    BS.emit_shannon_xor(c, [v[0], w_lo[17], w_lo[18], w_lo[19], w20, w21, w22, w23, w24], v[1], progs["v1_ret"], dp_cas)
    c.free_([v[1]])

    # Allocate constant-1 wire w[25] -> live 33 (avail = 2 -> END ring26 cap=2!)
    w25 = c.alloc(1)[0]
    c.x(w25)
    word = w_lo + [w20, w21, w22, w23, w24, w25]
    return word, rem0


def _self_test():
    import norm_root as NR
    import h1_m7 as H1
    from explore_m6_model import ref_norm, ref_root, nr_div_line, ref_main_w26, MAX_X

    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "progs_m7.json")) as f:
        data = json.load(f)
    progs = data["progs"]

    s1 = [0, 0, 0, 0, 1, 2, 3, 4]  # mix12
    s2 = [0, 0, 0, 1, 2, 3, 4, 5]
    rel1, rel2 = DS.derive_f4_lvl1_relations(m=7, F1=4, a1=9, s1=s1, a2=10, s2=s2)

    rng = np.random.default_rng(2026)
    xs = np.unique(np.concatenate([
        np.arange(1, 200, dtype=np.int64),
        rng.integers(1, MAX_X + 1, 2048, dtype=np.int64),
        np.array([MAX_X, 1 << 20, (1 << 20) - 1, 1 << 18], dtype=np.int64),
    ]))
    n_ref, k_ref = ref_norm(xs)
    Q_ref, _ = ref_root(n_ref, 7)
    d_ref = 2 * Q_ref + 1
    delta_ref = n_ref - 16 * d_ref * d_ref
    _, v1_r = nr_div_line(delta_ref, d_ref, 9, s1, F_shift=4)
    _, v2_r = nr_div_line(v1_r, d_ref, 10, s2, F_shift=0)
    U_r = -(v2_r + 1) >> 1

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
    su = (U_r < 0).astype(np.int64)
    Tu = np.where(U_r < 0, ~U_r, U_r)
    U_tot_r = U_r + h_hw[su, Tu >> 7]
    Y_ref, _, _ = ref_main_w26((1 << 26) + U_tot_r, d_ref, m=7, bt=5)

    # Full NORM -> ROOT -> CENTRE -> DIV1 -> DIV2 -> H1 -> MAIN -> UNDO at strict cap=35!
    c = Circ(n_fixed=22, cap=35)
    X = list(range(22))
    c.tag("NORM")
    F = NR.st_norm(c, X)
    c.tag("ROOT")
    NR.st_root_exact(c, X, 7)
    c.tag("CENTRE")
    NR.st_centre(c, X, 7)
    v = X[15:22]
    U, h1, h2 = DS.st_div1_div2_f4_lvl1(c, X, rel1, rel2, m=7, F1=4, a1=9, s1=s1, a2=10, s2=s2)
    assert len(h1) == 0 and len(h2) == 0
    c.tag("H1")
    c0 = H1.st_h1_m7(c, U, progs, list(F) + list(v))
    c.tag("MAIN")
    word, rem0 = st_main_bm_m7(c, U, v, progs, list(F) + [c0], bt=5)
    live_end = c.live
    fwd = list(c.ops)
    c.tag("UNDO")
    c.ops.extend(Circ.mirror_blocks(fwd, c.blocks))

    sim = Sim(len(xs), c.next, seed=2026)
    sim.set_word(X, xs)
    sim.run(fwd)
    Y_got = sim.get_word(word)
    assert np.array_equal(Y_got, Y_ref), f"WORD MISMATCH! bad={int(np.sum(Y_got != Y_ref))}/{len(xs)}"
    assert np.array_equal(sim.get_word(F), k_ref), "F mismatch at END!"

    sim.run(c.ops, start=len(fwd))
    assert np.array_equal(sim.get_word(X), xs), "X not restored after UNDO!"
    for q in range(22, c.next):
        assert not sim.q[q].any(), f"dirty ancilla q{q} after UNDO!"
    assert not sim.sign.any(), "phase sign error after UNDO!"

    print(f"FULL Q=35 m=7 (NORM..MAIN..UNDO) PASSED ({len(xs)} inputs)! peak={c.peak}q, live_at_END={live_end}, "
          f"total_tof={c.toffolis_exp():.1f}, stages={c.stage_counts()}, peaks={c.stage_peaks}", flush=True)


if __name__ == "__main__":
    _self_test()
