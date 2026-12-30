# SPDX-License-Identifier: Apache-2.0
"""Test the 22-bit q_w-chain HEAD reverse architecture!
In HEAD reverse:
  1. Compute q_w22 = w22(v[0..5], r[22]) onto clean wire 32; repay top_measure & join_sign (0T);
     HMR(r[22]) -> m_22, free r[22] (keeps C=3 free wires!).
  2. Run t=14 reverse on r[14..21] (8b, framed by q_w22), paying m_22 on c_8(14).
  3. Compute q_w23 = w23(v[1..5], q_w22) onto wire 22 (4T); repay owed[14] (0T);
     HMR(q_w22) -> m_w22, free 32 (C=3!), repay (-1)^(m_w22 * w22) from (v, q_w23, R15[21])!
  4. Run t=15 reverse on r[15..21] (7b, framed by q_w23), merging m_22 into debts[15][7]!
  5. Compute q_w24 = w24(v[2..5], q_w23) onto wire 32 (2T); repay owed[15] (0T);
     HMR(q_w23) -> m_w23, free 22 (C=3!), repay (-1)^(m_w23 * w23) from (v, q_w24, R16[21])!
  6. Run t=16 reverse on r[16..21] (6b, framed by q_w24), merging m_22 into debts[16][6]!
  7. Compute q_w25 = 1 ^ v5 ^ (v4 & q_w24) onto wire 22 (1T);
     HMR(q_w24) -> m_w24, free 32 (C=3!), repay (-1)^(m_w24 * w24) from (v, q_w25, R17[21])!
  8. Run t=17 reverse on r[17..21] (5b, framed by q_w25), merging m_22 into debts[17][5]!
  9. HMR(q_w25) -> m_w25, free 22 (C=4!), repay (-1)^(m_w25 * w25) from (v, R18[21]) or (v, U[18..20])!
 10. rev(init) on r[18..21] (1T) + repay (-1)^(m_22 * R18[22]) via Z+CZ (0T)!

Measure EXACT hidden-AND count (phase cost = 0.5 * hidden_ANDs!) for EVERY HMR repayment,
AND test if w22 has a 2-internal-AND (6T on 2 clean wires!) circuit,
AND test if r[21] can also be retired early!"""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fast_synth import load_cache, care_bitvecs, search_mc, min_quad_rank
from deep_audit_levers import solve_sat_mc
from mc_sat import extract_care_table


def find_min_hidden_for_phase(name, ins, y, max_h=2, try_sat=True):
    """For a phase (-1)^(m * y), cost is ONLY 0.5 * n_hidden! Quadratic part is FREE (CZ)!"""
    cv = care_bitvecs(ins, y)
    if cv is None:
        print(f"  {name:40s}: CONFLICTS!", flush=True)
        return None
    M, ones, xs, yt = cv
    # Check h=0 (pure quadratic => 0.0 T phase cost!)
    r0 = min_quad_rank(ones, xs, yt)
    if r0 is not None:
        print(f"  {name:40s}: M={M:3d} -> h=0 QUADRATIC!! (phase_T = 0.0 T, rk={r0[0]})", flush=True)
        return (0, r0[0], None)
    # Check h=1, 2 via search_mc
    res = search_mc(name, ins, y, max_hidden=max_h, trials1=2500, trials2=600)
    if res is not None:
        print(f"  {name:40s}: M={M:3d} -> h={res['hidden']} (phase_T = {0.5*res['hidden']:.1f} T, rk={res['rk']}, bit_T={res['cost']})", flush=True)
        return (res["hidden"], res["rk"], res)
    print(f"  {name:40s}: M={M:3d} -> > {max_h} hidden ANDs (search_mc)", flush=True)
    return None


def main():
    v, u13s = load_cache()
    Xs = u13s >> 1
    Xhi = Xs >> 1
    d = 129 + 2 * v
    h = (4096 + Xhi) // d
    vbits = [(v >> i) & 1 for i in range(6)]
    w25 = (h >> 3) & 1
    w24 = (h >> 2) & 1
    w23 = (h >> 1) & 1
    w22 = h & 1

    R18 = 8192 + Xs - 48 * d
    s17 = (R18 < 0).astype(np.int64)
    R17 = R18 - (1 - 2 * s17) * 8 * d
    s16 = (R17 < 0).astype(np.int64)
    R16 = R17 - (1 - 2 * s16) * 4 * d
    s15 = (R16 < 0).astype(np.int64)
    R15 = R16 - (1 - 2 * s15) * 2 * d
    s14 = (R15 < 0).astype(np.int64)
    R14 = R15 - (1 - 2 * s14) * d
    s13 = (R14 < 0).astype(np.int64)

    assert np.array_equal(1 - s17, w25)
    assert np.array_equal(1 - s16, w24)
    assert np.array_equal(1 - s15, w23)
    assert np.array_equal(1 - s14, w22)

    print("=== 1. Check PHASE cost (0.5 * hidden_ANDs) of uncomputing q_w22, q_w23, q_w24, q_w25 ===", flush=True)
    # (a) Uncompute q_w22 = w22 after t=14 reverse (r[14..21] = raw R15[14..21], wire 22 = q_w23 = w23)
    r15_21 = (R15 >> 7) & 1
    r15_20 = (R15 >> 6) & 1
    for desc, ins in [
        ("m_w22 from (v[0..5], w23, R15[21])", vbits + [w23, r15_21]),
        ("m_w22 from (v[1..5], w23, R15[21])", vbits[1:] + [w23, r15_21]),
        ("m_w22 from (v[0..5], R15[21])", vbits + [r15_21]),
        ("m_w22 from (v[1..5], R15[21])", vbits[1:] + [r15_21]),
        ("m_w22 from (v[0..5], w23, R15[20])", vbits + [w23, r15_20]),
        ("m_w22 from (v[0..5], w23, R15[20..21])", vbits + [w23, r15_20, r15_21]),
    ]:
        find_min_hidden_for_phase(desc, ins, w22, max_h=2)

    # (b) Uncompute q_w23 = w23 after t=15 reverse (r[15..21] = raw R16[15..21], wire 32 = q_w24 = w24)
    r16_21 = (R16 >> 7) & 1
    r16_20 = (R16 >> 6) & 1
    print()
    for desc, ins in [
        ("m_w23 from (v[1..5], w24, R16[21])", vbits[1:] + [w24, r16_21]),
        ("m_w23 from (v[2..5], w24, R16[21])", vbits[2:] + [w24, r16_21]),
        ("m_w23 from (v[1..5], R16[21])", vbits[1:] + [r16_21]),
        ("m_w23 from (v[2..5], R16[21])", vbits[2:] + [r16_21]),
        ("m_w23 from (v[1..5], w24, R16[20])", vbits[1:] + [w24, r16_20]),
    ]:
        find_min_hidden_for_phase(desc, ins, w23, max_h=2)

    # (c) Uncompute q_w24 = w24 after t=16 reverse (r[16..21] = raw R17[16..21], wire 22 = q_w25 = w25)
    r17_21 = (R17 >> 7) & 1
    r17_20 = (R17 >> 6) & 1
    print()
    for desc, ins in [
        ("m_w24 from (v[1..5], w25, R17[21])", vbits[1:] + [w25, r17_21]),
        ("m_w24 from (v[2..5], w25, R17[21])", vbits[2:] + [w25, r17_21]),
        ("m_w24 from (v[3..5], w25, R17[21])", vbits[3:] + [w25, r17_21]),
        ("m_w24 from (v[2..5], R17[21])", vbits[2:] + [r17_21]),
        ("m_w24 from (v[1..5], w25, R17[20])", vbits[1:] + [w25, r17_20]),
    ]:
        find_min_hidden_for_phase(desc, ins, w24, max_h=2)

    # (d) Uncompute q_w25 = w25 after t=17 reverse (r[17..21] = raw R18[17..21]) OR after rev(init) (U[18..20])!
    r18_21 = (R18 >> 7) & 1
    r18_20 = (R18 >> 6) & 1
    u20 = (Xs >> 6) & 1
    u19 = (Xs >> 5) & 1
    u18 = (Xs >> 4) & 1
    print()
    for desc, ins in [
        ("m_w25 from (v[2..5], R18[21])", vbits[2:] + [r18_21]),
        ("m_w25 from (v[3..5], R18[21])", vbits[3:] + [r18_21]),
        ("m_w25 from (v[0..5], R18[21])", vbits + [r18_21]),
        ("m_w25 from (v[2..5], R18[20])", vbits[2:] + [r18_20]),
        ("m_w25 from (v[2..5], U[18..20])", vbits[2:] + [u18, u19, u20]),
        ("m_w25 from (v[0..5], U[18..20])", vbits + [u18, u19, u20]),
    ]:
        find_min_hidden_for_phase(desc, ins, w25, max_h=2)

    print("\n=== 2. Check computing q_w22 on 2 clean wires (32=tgt, free=[33,34]): test (2 int, 4 out) = 6T ===", flush=True)
    # Check what via(c, ins, 32, program('w22'), r[:3], initial_zero=True) costs FIRST!
    ROOT = HERE.parent / "council58"
    sys.path.insert(0, str(ROOT / "engine"))
    sys.path.insert(0, str(ROOT / "engine" / "vendor"))
    import core
    from program import via, program
    for iz in (True, False):
        c = core.Tape(35)
        c.reclaim(range(22, 32))
        w32 = c.alloc()[0]
        via(c, list(range(28, 22, -1)) + [22], w32, program("w22"), [0, 1, 2], initial_zero=iz)
        print(f"  via(w22, 2 free wires, initial_zero={iz}): {c.toffolis_exp()} T, peak={c.peak}")
    # Also check via(w23, 2 free wires, initial_zero=True) and via(w24, 2 free wires, initial_zero=True)!
    for nm, n_in in [("w23", 6), ("w24", 5)]:
        c = core.Tape(35)
        c.reclaim(range(22, 32))
        w32 = c.alloc()[0]
        via(c, list(range(28, 28 - n_in + 1, -1)) + [22], w32, program(nm), [0, 1, 2], initial_zero=True)
        print(f"  via({nm}, 2 free wires, initial_zero=True): {c.toffolis_exp()} T, peak={c.peak}")

    # Check if w22 has an even cheaper (2 int, 3 out) or (2 int, 4 out) circuit via SAT!
    X22, y22 = extract_care_table(vbits + [s13], w22)
    print(f"  w22 care table: M={len(y22)}, n={X22.shape[1]}")
    st, sol, dt = solve_sat_mc(X22, y22, 2, 4, conf_limit=100000)
    print(f"  SAT w22 (int=2, out=4, tot=6T on 2 clean wires!): {st} ({dt:.2f}s)", flush=True)
    if st == "SAT":
        print("  SOLUTION:", sol)

if __name__ == "__main__":
    main()
