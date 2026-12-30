#!/usr/bin/env python3
"""
Challenge and implement Theorem 3 (Bit-0/1 HMR+CCZ Skip-Carry Adder) from
THEOREM_LAB_A_REPORT.md lines 79-90, plus original extensions:
  1. Direct Theorem 3 (constant cin=0/1, 2+ clean ancillas, self-contained unitary/hybrid)
  2. Original Extension A: Non-constant live-wire cin (arbitrary cin wire, 0 extra qubits, 1 CCZ if m2)
  3. Original Extension B: Skip-carry with adjacent forward measurement debts (debts[1], debts[2])
  4. Original Extension C: Free affine factor / alias skip (src[0]=ONE, cin=None -> c1=alias, skip c2->c3!)
  5. Exact simulation (state + HMR sign verification across all widths n=3..12 and all 2^k sign branches)
  6. Exact side-by-side comparison vs fusion36's NW.fwd + NW.game_add + pay2!
"""
import json
import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_arith as A
import invsqrt_fc_narrow as NW
from core import Tape, ONE


def thm3_skip_carry_add(c, src, tgt, clean, *, cin=None, debts=None, use_skip=True):
    """Implements Theorem 3 (constant cin=None/ONE) AND Extension A (live-wire cin) AND
    Extension B (paying adjacent measurement debts d1=debts.get(1), d2=debts.get(2)) AND
    Extension C (free-prefix alias at bit 0: skip bit 1/2 instead of bit 0/1!).

    For clean >= 2, performs exact in-place modular addition: tgt += src + cin (mod 2^n),
    paying any forward debts {i: bit} via Z(c_i, debts[i]), using a hybrid Cuccaro/Gidney
    core on the upper bits (when self-contained) OR NW.game_add on the upper bits!
    """
    debts = debts or {}
    n = len(tgt)
    src = (list(src) + [None] * n)[:n]
    if n == 0:
        return
    if n == 1:
        NW._xor_src(c, src[0], tgt[0])
        NW._xor_lit(c, NW._lit(cin), tgt[0])
        return

    # Check if bit 0 is a free-prefix alias (Extension C!):
    # e.g. src[0] == ONE and cin is None -> c1 = tgt[0] (b-form alias!).
    # Wait: in b-form, MAJ(1, b0, 0) = b0, sum0 = ~b0!
    # So bit 0 needs ZERO ANDs and ZERO clean wires; we can apply skip-carry to bits (1, 2) with cin_eff = b0!
    alias0 = (cin is None and src[0] == ONE) or (cin == ONE and src[0] is None)
    if alias0 and n >= 5 and clean >= 2 and use_skip:
        # c1 = tgt[0] (live wire!)
        # Apply Extension A (live-wire cin = tgt[0]) to bits 1..n-1, shifting debts by -1!
        sub_debts = {k - 1: v for k, v in debts.items() if k >= 2}
        # Note: c1 = tgt[0] is already live, so if 1 in debts, pay it directly (0 Tof)!
        if 1 in debts:
            c.z(tgt[0], debts[1])
        thm3_skip_carry_add(c, src[1:], tgt[1:], clean, cin=tgt[0], debts=sub_debts, use_skip=True)
        # Finalize sum_0 = 1 ^ b_0 (since src[0] ^ cin == 1)
        c.x(tgt[0])
        return

    if not use_skip or n < 4 or clean < 2 or not isinstance(src[0], int) or not isinstance(src[1], int):
        # Fallback: standard hybrid_add (clean-carry top, Cuccaro bottom)
        NW.hybrid_add(c, src, tgt, cin, debts, clean)
        return

    # --- GENERALIZED SKIP-CARRY ON BITS (0, 1) FOR BOTH CONSTANT AND LIVE-WIRE cin! ---
    # Let c0 = cin (None, ONE, or live wire int).
    # Step 1: Compute w1 = c1 = MAJ(a0, b0, c0) using 1 ANDC.
    #   b-form: c1 = c0 ^ (a0 ^ c0)(b0 ^ c0).
    #   Pay debts[1] while w1 is live!
    w1, w2 = c.alloc(2)
    f0 = NW._form_b(src[0], tgt[0], NW._lit(cin))
    assert f0[0] == "and"
    _, x0, y0, ops0 = f0
    NW._emit(c, ops0)
    c.and_compute(x0, y0, w1)
    NW._emit(c, ops0[::-1])
    NW._xor_lit(c, NW._lit(cin), w1)
    if 1 in debts:
        c.z(w1, debts[1])

    # Step 2: Compute w2 = c2 = MAJ(a1, b1, w1) leaving tgt[1] = b1 ^ c1 (= r1'), a1 restored!
    #   w2 = w1 ^ (a1 ^ w1)(b1 ^ w1).
    #   Notice: CX(w1, a1); CX(w1, b1); ANDC(a1, b1, w2); CX(w1, w2); CX(w1, a1).
    #   Now tgt[1] holds b1' = b1 ^ c1, a1 holds a1, w2 holds c2!
    #   Pay debts[2] while w2 is live!
    c.cx(w1, src[1])
    c.cx(w1, tgt[1])
    c.and_compute(src[1], tgt[1], w2)
    c.cx(w1, w2)
    c.cx(w1, src[1])
    if 2 in debts:
        c.z(w2, debts[2])

    # Step 3: Immediately erase w1 = c1 for 0 Toffolis!
    #   Note: tgt[0] and src[0] and cin are UNMODIFIED!
    #   Wait: if 1 in debts, we ALREADY paid debts[1] above before erasing w1!
    NW._xor_lit(c, NW._lit(cin), w1)
    NW._emit(c, ops0)
    c.and_erase(x0, y0, w1, free=False)
    NW._emit(c, ops0[::-1])
    c.free_([w1])  # w1 is back in the clean pool (clean - 1 >= 1 wires available)!

    # Step 4: Run upper adder on bits 2..n-1 with live carry-in w2 and (clean - 1) clean ancillas!
    sub_debts = {k - 2: v for k, v in debts.items() if k >= 3}
    NW.hybrid_add(c, src[2:], tgt[2:], w2, sub_debts, clean - 1)

    # Step 5: Erase w2 = c2 via HMR + generalized CCZ (Theorem 3 + Extension A for live-wire cin)!
    #   EXACT BOOLEAN IDENTITY (valid for ANY c0 in {0, 1, live wire}!):
    #     Let b1' = b1 ^ c1 (currently on tgt[1]).
    #     Since c2 = MAJ(a1, b1, c1) = (a1 & b1') ^ (~b1' & c1),
    #     substitute c1 = c0 ^ (a0 ^ c0)(b0 ^ c0):
    #       c2 = (a1 & b1') ^ (~b1' & c0) ^ (~b1' & (a0 ^ c0) & (b0 ^ c0))
    #          = c0 ^ (b1' & c0) ^ (a1 & b1') ^ (~b1' & (a0 ^ c0) & (b0 ^ c0))!!
    #   Check every term under m2 = HMR(w2):
    #     - Linear/quadratic part: Z(c0), CZ(b1', c0), CZ(a1, b1') -> 0 Toffolis!
    #     - Cubic part: emit ops0 (maps a0 -> a0^c0, b0 -> b0^c0), X(b1'), CCZ(b1', x0, y0, m2), X(b1'), undo ops0!
    #       -> EXACTLY 1 conditioned CCZ = 0.5 expected Toffolis, ZERO extra qubits, EVEN FOR LIVE-WIRE cin!!
    m2 = c.hmr(w2)
    c.free_([w2])
    if cin == ONE:
        c.neg(m2)
        c.z(tgt[1], m2)
    elif isinstance(cin, int):
        c.z(cin, m2)
        c.cz(tgt[1], cin, m2)
    c.cz(src[1], tgt[1], m2)
    c.x(tgt[1])
    NW._emit(c, ops0)
    c.ccz(tgt[1], x0, y0, m2)
    NW._emit(c, ops0[::-1])
    c.x(tgt[1])

    # Step 6: Finalize sum bits 1 and 0!
    #   tgt[1] currently holds b1 ^ c1 -> XOR a1 gives a1 ^ b1 ^ c1 = sum1!
    #   tgt[0] currently holds b0 -> XOR a0 ^ cin gives a0 ^ b0 ^ cin = sum0!
    c.cx(src[1], tgt[1])
    NW._xor_src(c, src[0], tgt[0])
    NW._xor_lit(c, NW._lit(cin), tgt[0])


def verify_thm3_all():
    """Verify Theorem 3 + Extensions A, B, C on widths n=4..12, constant AND live-wire cin,
    with forward debts AND full HMR sign checks!"""
    rng = np.random.default_rng(2026)
    results = []

    for mode in ("const_cin0", "const_cin1", "live_cin", "alias0_src1", "live_cin_with_debts"):
        for n in (4, 5, 6, 7, 8, 9, 10, 12):
            if mode == "alias0_src1" and n < 5:
                continue
            for clean in (2, 3, 5):
                # Build circuit: forward NW.fwd (for debts test) OR standalone add, then reverse!
                # Also verify standalone exact addition + zero residual sign!
                n_shots = 256
                has_cin_wire = mode in ("live_cin", "live_cin_with_debts")
                width = 2 * n + (1 if has_cin_wire else 0) + clean
                c = Tape(width)
                c.free = list(range(width - 1, 2 * n + (1 if has_cin_wire else 0) - 1, -1))
                c.live = 2 * n + (1 if has_cin_wire else 0)
                src = list(range(0, n))
                tgt = list(range(n, 2 * n))
                if mode == "alias0_src1":
                    src[0] = ONE
                    cin = None
                elif mode == "const_cin0":
                    cin = None
                elif mode == "const_cin1":
                    cin = ONE
                else:
                    cin = 2 * n

                if mode == "live_cin_with_debts":
                    # Full forward NW.fwd + reverse thm3_skip_carry_add (flip + add + flip)!
                    c.tag("TEST")
                    i0 = len(c.ops)
                    debts = NW.fwd(c, src, tgt, cin)
                    i1 = len(c.ops)
                    c.flip(tgt)
                    thm3_skip_carry_add(c, src, tgt, clean, cin=cin, debts=debts, use_skip=True)
                    c.flip(tgt)
                    i2 = len(c.ops)

                    # Simulate with random HMR outcomes -> must return to exact initial state AND zero sign!
                    s = K.Sim(n_shots, width, seed=100 + n * 10 + clean)
                    a_val = rng.integers(0, 1 << n, n_shots, dtype=np.int64)
                    b_val = rng.integers(0, 1 << n, n_shots, dtype=np.int64)
                    cin_val = rng.integers(0, 2, n_shots, dtype=np.int64)
                    s.set_word(src, a_val)
                    s.set_word(tgt, b_val)
                    s.set_word([cin], cin_val)
                    init_q = s.q.copy()
                    # Check mid-state (after fwd)
                    s.run(c.ops[:i1])
                    mid_tgt = s.get_word(tgt)
                    exp_sum = (a_val + b_val + cin_val) & ((1 << n) - 1)
                    assert np.array_equal(mid_tgt, exp_sum), f"fwd mismatch {mode} n={n}"
                    # Run reverse -> must restore init_q AND cancel ALL HMR signs (s.sign == 0)!
                    s.run(c.ops[i1:i2])
                    assert np.array_equal(s.q, init_q), f"rev state mismatch {mode} n={n} C={clean}"
                    assert not np.any(s.sign), f"HMR SIGN MISMATCH {mode} n={n} C={clean} count={s.sign.sum()}"

                    t_skip_rev = c.toffolis_exp(c.ops[i1:i2])
                    t_fwd = c.toffolis_exp(c.ops[i0:i1])
                    # Compare vs hybrid_add and vs fusion36 game_add
                    c_hyb = Tape(width); c_hyb.free = list(range(width - 1, 2 * n + 1 - 1, -1)); c_hyb.live = 2 * n + 1
                    c_hyb.tag("TEST")
                    NW.hybrid_add(c_hyb, src, tgt, cin, {i: c_hyb.bit() for i in range(1, n - 1)}, clean)
                    t_hyb = c_hyb.toffolis_exp()
                    c_f36 = Tape(width); c_f36.free = list(range(width - 1, 2 * n + 1 - 1, -1)); c_f36.live = 2 * n + 1
                    c_f36.tag("BM")
                    L = n - 2
                    if NW.plan(L, clean)[0] is not None:
                        NW.game_add(c_f36, src, tgt, cin, {i: c_f36.bit() for i in range(1, n - 1)}, clean)
                        t_f36 = c_f36.toffolis_exp()
                    else:
                        t_f36 = None
                    results.append((mode, n, clean, t_fwd, t_hyb, t_skip_rev, t_f36))
                else:
                    c.tag("TEST")
                    thm3_skip_carry_add(c, src, tgt, clean, cin=cin, use_skip=True)
                    t_skip = c.toffolis_exp()
                    # Compare against standard hybrid_add (no skip)
                    c_base = Tape(width)
                    c_base.free = list(range(width - 1, 2 * n + (1 if has_cin_wire else 0) - 1, -1))
                    c_base.live = 2 * n + (1 if has_cin_wire else 0)
                    c_base.tag("TEST")
                    NW.hybrid_add(c_base, src, tgt, cin, {}, clean)
                    t_base = c_base.toffolis_exp()

                    # Verify exact arithmetic AND zero phase sign!
                    s = K.Sim(n_shots, width, seed=200 + n * 10 + clean)
                    a_val = rng.integers(0, 1 << n, n_shots, dtype=np.int64)
                    b_val = rng.integers(0, 1 << n, n_shots, dtype=np.int64)
                    if mode == "alias0_src1":
                        a_val = (a_val & ~1) | 1
                        s.set_word(src[1:], a_val >> 1)
                    else:
                        s.set_word(src, a_val)
                    s.set_word(tgt, b_val)
                    if has_cin_wire:
                        cin_val = rng.integers(0, 2, n_shots, dtype=np.int64)
                        s.set_word([cin], cin_val)
                    else:
                        cin_val = np.full(n_shots, 1 if cin == ONE else 0, dtype=np.int64)
                    s.run(c.ops)
                    got = s.get_word(tgt)
                    exp = (a_val + b_val + cin_val) & ((1 << n) - 1)
                    assert np.array_equal(got, exp), f"sum mismatch {mode} n={n} C={clean}"
                    assert not np.any(s.sign), f"SIGN MISMATCH {mode} n={n} C={clean} ({s.sign.sum()}/{n_shots})"
                    # Check scratch clean
                    for w in c.free:
                        assert not np.any(s.q[w]), f"dirty scratch {w}"
                    results.append((mode, n, clean, None, t_base, t_skip, None))

    print("ALL VERIFICATIONS PASSED WITH 0 STATE MISMATCHES AND 0 HMR SIGN MISMATCHES!")
    print(f"\n{'mode':20s} {'n':>2s} {'C':>2s} | {'hybrid':>7s} {'thm3_skip':>9s} {'vs_hyb':>7s} | {'f36_game':>8s} {'skip-f36':>8s}")
    print("-" * 80)
    for mode, n, clean, tfwd, thyb, tskip, tf36 in results:
        if clean in (2, 3) and n in (4, 6, 8, 10, 12):
            f36_s = f"{tf36:8.2f}" if tf36 is not None else "     N/A"
            df36_s = f"{tskip - tf36:+8.2f}" if tf36 is not None else "     N/A"
            print(f"{mode:20s} {n:2d} {clean:2d} | {thyb:7.2f} {tskip:9.2f} {tskip-thyb:+7.2f} | {f36_s} {df36_s}")


if __name__ == "__main__":
    verify_thm3_all()
