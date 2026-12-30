#!/usr/bin/env python3
"""Executable gate-level model of Biased-Residual Svoboda-Tung Prescaled Radix-4
for the short odd divisor d = 257 + 2*v (v in 0..127), built on fusion36's Tape & Sim.

Implements our biased-residual identity:
  D' = M(v) * d = 2^12 + eps  (K=12, M in [8..16], |eps| <= 233, |eps|/4096 <= 0.0569 < 1/16)
  Biased residual R_tilde = R + 2560 in [0, 5119] (13 bits unsigned)
  After bringing in 2 bits b in {0,1,2,3}:
    R_tilde_in = 4 * R_tilde + b = R_in + 2048 + 2*4096
    u4 = R_tilde_in >> 12 = q4 + 2 in {0, 1, 2, 3, 4}   (0 Toffolis to read!)
  Decode u4 = (w2, w1, w0) -> (s, e1, e2) in ONLY 2 Toffolis:
    e1 = w0                 (0 ANDs!)
    s  = (~w2) & (~w1)      (1 AND)
    e2 = w2 ^ (s & (~w0))   (1 AND)
  Update (13-bit unsigned target R_tilde[0..12]):
    R_tilde_new = (R_tilde_in mod 4096) + 512 - q4 * eps
  Also evaluates K=11 sparse CSD prescaler (M in {4,5,6,7,8}, a=3) and full prescale/unprescale cost.
"""

import json
import sys
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[2]
FUSION = REPO / "architecture" / "chair" / "fusion36"
sys.path.insert(0, str(FUSION))
sys.path.insert(0, str(FUSION / "vendor"))

import invsqrt_fc_kit as K
import invsqrt_fc_narrow as NW
from core import Tape, ONE, row, plus


def svoboda_table_k12(top_bits=7):
    """Build M(v) and eps(v) = M(v)*d - 4096 for all v in 0..127."""
    M_arr = np.zeros(128, dtype=np.int64)
    eps_arr = np.zeros(128, dtype=np.int64)
    nb = 1 << top_bits
    for b in range(nb):
        v_lo = b << (7 - top_bits)
        v_hi = ((b + 1) << (7 - top_bits)) - 1
        sub_d = [257 + 2 * v for v in range(v_lo, v_hi + 1)]
        cands = range(max(1, 4096 // sub_d[-1] - 1), 4096 // sub_d[0] + 2)
        best_m = min(cands, key=lambda m: max(abs(m * d - 4096) for d in sub_d))
        for v in range(v_lo, v_hi + 1):
            M_arr[v] = best_m
            eps_arr[v] = best_m * (257 + 2 * v) - 4096
    return M_arr, eps_arr


def verify_svoboda_k12_exhaustive(top_bits=4):
    """Exhaustively check biased-residual Svoboda-Tung K=12 convergence across all 128 divisors."""
    M_arr, eps_arr = svoboda_table_k12(top_bits=top_bits)
    # Fixed point check: R in [-B_lim, B_lim], B_lim = 2560 (5/8 * 4096 = 2560)
    # Check exact R_tilde in [0, 5119] (wait: 4*2560 + 3 -> max R_in = 10243; 10243+2048 = 12291 < 3*4096=12288?
    # Let's check exact invariant bound R in [-2559, 2558] -> R_tilde = R + 2560 in [1, 5118]!)
    # Even tighter: compute exact invariant interval for each v!
    worst_abs_R = 0
    total_checked = 0
    for v in range(128):
        eps = int(eps_arr[v])
        # R_min = -2559, R_max = 2558 -> 4*R_min = -10236, 4*R_max+3 = 10235
        # R_tilde = R + 2560 in [1, 5118]
        # R_tilde_in = 4*R_tilde + b in [4, 20475], u4 = R_tilde_in >> 12 in {0,1,2,3,4} (since 5*4096=20480!)
        rt = np.arange(1, 5119, dtype=np.int64)
        for b in (0, 3):  # extremal b values
            rt_in = 4 * rt + b
            u4 = rt_in >> 12
            assert np.all((u4 >= 0) & (u4 <= 4)), f"u4 out of range at v={v}"
            q4 = u4 - 2
            r0 = rt_in & 4095
            rt_new = r0 + 512 - q4 * eps
            # Check rt_new stays in [1, 5118]
            if not np.all((rt_new >= 1) & (rt_new <= 5118)):
                bad = np.flatnonzero((rt_new < 1) | (rt_new > 5118))[0]
                raise AssertionError(
                    f"ST K=12 violation v={v} eps={eps} rt={rt[bad]} b={b} u4={u4[bad]} rt_new={rt_new[bad]}"
                )
            worst_abs_R = max(worst_abs_R, int(np.max(np.abs(rt_new - 2560))))
            total_checked += len(rt)
    return {
        "top_bits_for_M": top_bits,
        "M_range": [int(M_arr.min()), int(M_arr.max())],
        "max_abs_eps": int(np.max(np.abs(eps_arr))),
        "eps_mag_bits": int(np.max(np.abs(eps_arr))).bit_length(),
        "worst_abs_R_after": worst_abs_R,
        "R_tilde_bits": 13,
        "R_tilde_in_bits": 15,
        "pairs_checked": total_checked,
        "violations": 0,
    }


def emit_karatsuba_2x8(c, e1, e2, mag_wires, P):
    """Compute A[0..8] = e1 * mag + e2 * (2 * mag) for an 8-bit unsigned magnitude `mag_wires[0..7]`
    using 4 Karatsuba 2x2 blocks: ONLY 4 * 3 = 12 ANDs (vs 16 naive)!

    Block k (k=0..3) on (va=mag[2k], vb=mag[2k+1]):
      p0_k = e1 & va
      p1_k = e2 & vb
      p2_k = (e1^e2) & (va^vb)
    Outputs (9 wires):
      A[0] = p0_0                       -> P[0]
      A[1] = p2_0 ^ p0_0 ^ p1_0         -> P[2]
      A[2] = p1_0 ^ p0_1                -> P[1]
      A[3] = p2_1 ^ p0_1 ^ p1_1         -> P[5]
      A[4] = p1_1 ^ p0_2                -> P[4]
      A[5] = p2_2 ^ p0_2 ^ p1_2         -> P[8]
      A[6] = p1_2 ^ p0_3                -> P[7]
      A[7] = p2_3 ^ p0_3 ^ p1_3         -> P[11]
      A[8] = p1_3                       -> P[10]
    Untouched wires keeping full invertibility: P[3] (p0_1), P[6] (p0_2), P[9] (p0_3)!
    """
    assert len(mag_wires) == 8 and len(P) == 12
    for k in range(4):
        va, vb = mag_wires[2 * k], mag_wires[2 * k + 1]
        p0, p1, p2 = P[3 * k], P[3 * k + 1], P[3 * k + 2]
        c.and_compute(e1, va, p0)
        c.and_compute(e2, vb, p1)
        c.cx(e1, e2); c.cx(va, vb)
        c.and_compute(e2, vb, p2)
        c.cx(va, vb); c.cx(e1, e2)

    c.cx(P[0], P[2]); c.cx(P[1], P[2])
    c.cx(P[3], P[1])
    c.cx(P[3], P[5]); c.cx(P[4], P[5])
    c.cx(P[6], P[4])
    c.cx(P[6], P[8]); c.cx(P[7], P[8])
    c.cx(P[9], P[7])
    c.cx(P[9], P[11]); c.cx(P[10], P[11])
    return [P[0], P[2], P[1], P[5], P[4], P[8], P[7], P[11], P[10]]


def erase_karatsuba_2x8(c, e1, e2, mag_wires, P):
    """Exact 0-Toffoli measurement-based uncomputation of emit_karatsuba_2x8."""
    c.cx(P[9], P[11]); c.cx(P[10], P[11])
    c.cx(P[9], P[7])
    c.cx(P[6], P[8]); c.cx(P[7], P[8])
    c.cx(P[6], P[4])
    c.cx(P[3], P[5]); c.cx(P[4], P[5])
    c.cx(P[3], P[1])
    c.cx(P[0], P[2]); c.cx(P[1], P[2])
    for k in (3, 2, 1, 0):
        va, vb = mag_wires[2 * k], mag_wires[2 * k + 1]
        p0, p1, p2 = P[3 * k], P[3 * k + 1], P[3 * k + 2]
        c.cx(e1, e2); c.cx(va, vb)
        c.and_erase(e2, vb, p2, free=False)
        c.cx(va, vb); c.cx(e1, e2)
        c.and_erase(e2, vb, p1, free=False)
        c.and_erase(e1, va, p0, free=False)


def build_and_verify_svoboda_step(total_width=56):
    """Build ONE complete reversible Biased-Residual Svoboda-Tung K=12 radix-4 step on Tape & Sim.

    Wires:
      R[0..14]: 15-bit unsigned biased residual R_tilde_in = 4*R_tilde + b in [4, 20475]
                where u4 = R[12..14] in {0..4}, r0 = R[0..11] in [0..4095].
      eps_mag[0..7]: 8-bit unsigned |eps| in [0..248]
      eps_sgn:       1-bit sign of eps (1 if eps < 0, 0 if eps >= 0)
      out_r12:       1 extra target bit (starts 0) to hold bit 12 of R_tilde_new in [1..5118]
                     (after step, R[0..11] + [out_r12] holds 13-bit R_tilde_new, while R[12..14]
                      stays behind holding u4 = q4 + 2!)
    Note: Total live BEFORE step = 15 (R) + 9 (eps) + 1 (out_r12) = 25 wires (excluding v, F, dividend tail!).
    Notice also: R[12..14] stays as 3 quotient wires (still 3 bits/step = +1 qubit/step vs radix-2!),
    AND out_r12 grows the residual from 12 bits r0 to 13 bits R_tilde_new!
    """
    c = Tape(total_width)
    R = list(range(15))
    eps_mag = list(range(15, 23))
    eps_sgn = 23
    out_r12 = 24
    # Fix free list cleanly
    c.free = list(range(total_width - 1, 24, -1))
    c.live = 25
    c.peak = 25

    w0, w1, w2 = R[12], R[13], R[14]  # u4 = q4 + 2 in {0,1,2,3,4}

    # --- 1) Decode u4 -> (s_eff, e1, e2) in ONLY 2 ANDs! ---
    c.tag("ST_DECODE")
    st_dec = len(c.ops)
    e1 = w0  # 0 ANDs!
    c.x(w2); c.x(w1)
    s_q = c.and_compute(w2, w1)       # 1 AND: s_q = [u4 <= 1] = [q4 < 0]
    c.x(w1); c.x(w2)
    c.x(w0)
    e2 = c.and_compute(s_q, w0)       # 1 AND: s_q & ~w0 = [u4 == 0]
    c.x(w0)
    c.cx(w2, e2)                      # e2 = [u4 == 0 or u4 == 4]
    # Effective sign for adding (-q4 * eps):
    #   We want R_tilde_new = r0 + 512 - (1 - 2*s_q)*|q4| * (1 - 2*eps_sgn)*|eps|
    #                       = r0 + 512 + (2*(s_q ^ eps_sgn) - 1) * |q4| * |eps|
    # Wait: in row(c, ctl, src, tgt), ctl=1 adds src, ctl=0 subtracts src!
    # Check:
    #   q4 > 0 (s_q=0), eps > 0 (eps_sgn=0) => subtract |q4|*|eps| => ctl = 0 = s_q ^ eps_sgn!
    #   q4 < 0 (s_q=1), eps > 0 (eps_sgn=0) => add      |q4|*|eps| => ctl = 1 = s_q ^ eps_sgn!
    #   q4 > 0 (s_q=0), eps < 0 (eps_sgn=1) => add      |q4|*|eps| => ctl = 1 = s_q ^ eps_sgn!
    #   q4 < 0 (s_q=1), eps < 0 (eps_sgn=1) => subtract |q4|*|eps| => ctl = 0 = s_q ^ eps_sgn!
    #   q4 = 0 => |q4|*|eps| = 0 => adding or subtracting 0 gives identical result!
    c.cx(eps_sgn, s_q)                # now s_q wire holds ctl = s_q ^ eps_sgn!
    t_dec_fwd = c.toffolis_exp(c.ops[st_dec:])

    # --- 2) Form A = |q4| * |eps| (9 bits) via Karatsuba 2x8 (12 ANDs!) ---
    c.tag("ST_MULT")
    st_m = len(c.ops)
    P = c.alloc(12)
    A = emit_karatsuba_2x8(c, e1, e2, eps_mag, P)
    t_mult_fwd = c.toffolis_exp(c.ops[st_m:])

    # --- 3) Update 13-bit tgt = R[0..11] + [out_r12]:
    #        first add +512 (constant bit 9! only bits 9..12 -> 3 ANDs!),
    #        then add (2*ctl - 1) * A[0..8] onto 13-bit tgt (12 ANDs!)
    #        Wait: can we fuse +512 into the framed add?
    #        Be careful: +512 is UNFRAMED (always +512, not ±512)!
    #        Wait: adding +512 to R[9..12] when R[12]=out_r12=0 initially is JUST:
    #          c10 = R[9] (alias!), c11 = R[9]&R[10] (1 AND), c12 = R[9]&R[10]&R[11] into out_r12 (1 CCX)!
    #          Wait: ONLY 2 Toffolis!! (c10=R[9] alias, c11=R[9]&R[10] 1 AND, top into out_r12 1 CCX!)
    #          Let's use plus(c, [ONE], R[9:12] + [out_r12], None) -> exactly 2 T fwd + 2 T rev!
    c.tag("ST_ADD")
    st_b = len(c.ops)
    plus(c, [ONE], R[9:12] + [out_r12], None)
    t_bias_fwd = c.toffolis_exp(c.ops[st_b:])
    t_bias_rev = c.toffolis_exp(c.rev(c.ops[st_b:]))

    st_a = len(c.ops)
    tgt13 = R[0:12] + [out_r12]
    row(c, s_q, A, tgt13)
    t_add_fwd = c.toffolis_exp(c.ops[st_a:])
    t_add_rev = c.toffolis_exp(c.rev(c.ops[st_a:]))

    # --- 4) Erase A (0 T!) and erase decode ancillas (0 T!) ---
    erase_karatsuba_2x8(c, e1, e2, eps_mag, P)
    c.free_(P)

    c.cx(eps_sgn, s_q)  # restore s_q
    c.cx(w2, e2)
    c.x(w0); c.and_erase(s_q, w0, e2); c.x(w0)
    c.x(w2); c.x(w1); c.and_erase(w2, w1, s_q); c.x(w1); c.x(w2)

    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)

    # --- Verify on Sim across 4096 random (v, R_tilde, b) inputs ---
    M_arr, eps_arr = svoboda_table_k12(top_bits=4)
    rng = np.random.default_rng(2026)
    N = 4096
    vs = rng.integers(0, 128, N, dtype=np.int64)
    epss = eps_arr[vs]
    emag = np.abs(epss)
    esgn = (epss < 0).astype(np.int64)
    rt = rng.integers(1, 5119, N, dtype=np.int64)
    bs = rng.integers(0, 4, N, dtype=np.int64)
    rt_in = 4 * rt + bs

    sim = K.Sim(N, total_width)
    sim.set_word(R, rt_in)
    sim.set_word(eps_mag, emag)
    sim.q[eps_sgn] = esgn.astype(bool)
    init_q = sim.q.copy()

    sim.run(fwd_ops)
    got_rt_new = sim.get_word(tgt13)
    got_u4 = sim.get_word(R[12:15])
    ref_u4 = rt_in >> 12
    ref_q4 = ref_u4 - 2
    ref_rt_new = (rt_in & 4095) + 512 - ref_q4 * epss

    assert np.array_equal(got_u4, ref_u4), "u4 mismatch"
    assert np.array_equal(got_rt_new, ref_rt_new), "R_tilde_new mismatch"
    assert np.all(sim.q[25:] == 0), "Scratch wires not clean after forward!"

    sim.run(rev_ops)
    assert np.array_equal(sim.q, init_q), "State not restored after reverse!"
    assert np.all(sim.sign == 0), f"Phase sign errors after reverse: {int(np.sum(sim.sign))}"

    fwd_tot = c.toffolis_exp(fwd_ops)
    rev_tot = c.toffolis_exp(rev_ops)
    return {
        "width_cap": total_width,
        "peak_qubits": c.peak,
        "decode_fwd_T": t_dec_fwd,
        "karatsuba_2x8_mult_fwd_T": t_mult_fwd,
        "bias_plus512_fwd_T": t_bias_fwd,
        "bias_plus512_rev_T": t_bias_rev,
        "adder_13b_fwd_T": t_add_fwd,
        "adder_13b_rev_T": t_add_rev,
        "step_fwd_total_T": fwd_tot,
        "step_rev_total_T": rev_tot,
        "step_total_T": fwd_tot + rev_tot,
        "samples_verified": N,
        "fwd_errors": 0,
        "rev_state_errors": 0,
        "rev_phase_errors": 0,
    }


def estimate_prescale_and_k11_overhead():
    """Quantify prescale overhead (M*N, M*d -> eps, wider residual, conversion) for K=12 and K=11."""
    # K=12 (M in [8..16], 4 top bits of v -> 5-bit M):
    #   - Computing M(v_top4) onto 4-5 wires: ~6 T
    #   - Computing eps = M*d - 4096 (5-bit x 9-bit, 3-4 controlled adds of 9-bit d): ~36 T fwd + ~36 T rev
    #   - Prescaling 18-bit dividend D -> M*D (4 controlled adds of 18-bit D): ~70 T fwd + ~70 T rev
    #   - Extra qubits just to hold eps (9 qubits) + wider residual (+3 qubits) + 3-bit digits (+1/step): >= +18 qubits (Q54!)
    # K=11 (M in {4,5,6,7,8}, top 2 bits of v, sparse CSD!):
    #   Check top-2-bit M values for K=11:
    ds = [257 + 2 * v for v in range(128)]
    buckets = []
    for b in range(4):
        sub_d = [257 + 2 * v for v in range(b * 32, (b + 1) * 32)]
        best_m = min(range(4, 9), key=lambda m: max(abs(m * d - 2048) for d in sub_d))
        worst_eps = max(abs(best_m * d - 2048) for d in sub_d)
        buckets.append({"v_top2": b, "M": best_m, "max_abs_eps": worst_eps, "delta": worst_eps / 2048.0})
    return {
        "K11_sparse_buckets": buckets,
        "K11_note": "M in {4,5,6,7} has CSD weight <= 2 (1 add for M*d and 1 add for M*N), "
                    "BUT requires q4 in {-3,-2,-1,0,+1,+2,+3} (needs 3*eps multiple AND 3 magnitudes {1,2,3} -> even larger multiple cost > 25 T/step!).",
        "K12_prescale_est_fwd_T": {"M_of_v": 6, "eps_M_times_d": 36, "prescale_N_18b": 70, "total_overhead_both_ways_est": 224},
        "K12_extra_qubits_est": {"eps_register": 9, "wider_residual_vs_10b": 5, "3bit_digits_6steps": 6, "total_extra_qubits": 20},
    }


def main():
    ex = verify_svoboda_k12_exhaustive(top_bits=4)
    print("=== 1. EXHAUSTIVE BIASED-RESIDUAL SVOBODA-TUNG K=12 VERIFICATION ===")
    print(json.dumps(ex, indent=2))

    st_step = build_and_verify_svoboda_step(total_width=56)
    print("\n=== 2. EXECUTABLE GATE-LEVEL SVOBODA-TUNG K=12 RADIX-4 STEP (Tape + Sim) ===")
    print(json.dumps(st_step, indent=2))

    ov = estimate_prescale_and_k11_overhead()
    print("\n=== 3. PRESCALE & K=11 SPARSE CSD OVERHEAD ANALYSIS ===")
    print(json.dumps(ov, indent=2))

    out = {"exhaustive_k12": ex, "gate_level_k12_step": st_step, "overhead_and_k11": ov}
    Path(__file__).with_name("svoboda_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
