#!/usr/bin/env python3
"""Executable gate-level model of the Collapsed 2-Digit Non-Restoring Identity
(q4 = 2*sigma1 + sigma2 in {-3, -1, +1, +3}) on fusion36's Tape & Sim,
PLUS exact machine-checked Algebraic Degree & GF(2) Bilinear Rank lower-bound proofs!

Algebraic Identity:
  Two consecutive non-restoring radix-2 steps on 12-bit signed R (s1 = R[11], sigma1 = 1 - 2*s1):
    R1 = R - sigma1 * (2*d),    s2 = [R1 < 0] = carry_out of framed R[1..10] + d
    R2 = R1 - sigma2 * d = R - sigma1 * (1 + 2*m) * d,   where m = 1 ^ s1 ^ s2 in {0, 1}.
  Since d = [1, v0..v6, 1] and 3*d = [1, ~v0, z2..z10]:
    M(m) = d ^ (m & (d ^ 3d)) has:
      M[0] = ONE       (constant! -> c1 = R[0] alias, 0 ANDs!)
      M[1] = v0 ^ m    (linear!   -> 0 ANDs!)
      M[2..10]         (9 variable bits -> 9 ANDs via m & diff[2..10], erased in 0 T!)
  Zero digit-conversion cost: (s1, s2) ARE the exact original fusion36 digits!
  Also tests:
    - Exact HMR-replayed Gidney comparator in reverse (8.0 T fwd, 3.5 T rev expected!)
    - Asymmetric reverse-only collapse & HMR carry-debt coupling trap
    - Exact ANF degree of s2 and R2[9] and exact GF(2) bilinear rank of multiple formation!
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


def emit_gidney_compare_top_carry(c, src, tgt, out_wire):
    """Compute top carry c_{n-1} of (tgt + src) XORed into out_wire, WITHOUT modifying tgt!
    Assumes src[0] = ONE, cin = None, len(tgt) = 10 -> c1 = tgt[0] (alias!),
    computes c2..c8 via 7 and_compute, XORs c9 into out_wire via 1 CCX, erases c8..c2 via and_erase (0 T)!
    Total forward: 8.0 T! Peak extra wires: 7 clean wires!
    """
    n = len(tgt)
    assert n == 10 and src[0] == ONE and src[8] == ONE and src[9] is None
    # c1 = tgt[0] (alias, 0 T)
    carries = [tgt[0]]
    for i in range(1, 8):
        a, b, cc = src[i], tgt[i], carries[-1]
        c.cx(cc, a); c.cx(cc, b)
        t = c.and_compute(a, b)
        c.cx(cc, t)
        c.cx(cc, b); c.cx(cc, a)
        carries.append(t)
    # Top carry c9 = MAJ(ONE, tgt[8], c8) = tgt[8] | c8 = c8 ^ ((1^c8) & (1^tgt[8]))?
    # Simpler: MAJ(1, b, c) = c ^ ((1^c) & (b^c)) -> wait: b | c = 1 ^ (~b & ~c) = c ^ (b & ~c)!
    # Check: c8=0 -> b; c8=1 -> 1. So c8 ^ (b & ~c8) = b | c8!
    c8, b8 = carries[-1], tgt[8]
    c.cx(c8, out_wire)
    c.x(c8)
    c.ccx(c8, b8, out_wire)
    c.x(c8)
    # Also XOR tgt[9] (since sum bit 9 = tgt[9] ^ src[9] ^ c9, src[9] = 0!)
    c.cx(tgt[9], out_wire)
    # Erase carries c8..c2 in reverse (0 T!)
    for i in range(7, 0, -1):
        a, b, cc, t = src[i], tgt[i], carries[i - 1], carries[i]
        c.cx(cc, a); c.cx(cc, b)
        c.cx(cc, t)
        c.and_erase(a, b, t)
        c.cx(cc, b); c.cx(cc, a)


def emit_gidney_compare_phase_repay(c, src, tgt, m_bit):
    """Repay phase (-1)^(m_bit * (tgt[9] ^ c9)) using ONLY 7 * 0.5 = 3.5 T expected!
    When m_bit == 0: 0 Toffolis!
    When m_bit == 1: recompute c2..c8 via cand_compute (7 * 0.5 = 3.5 T), pay CZ(c8, b8) (0 T!), cand_erase (0 T)!
    """
    assert len(tgt) == 10 and src[0] == ONE and src[8] == ONE and src[9] is None
    c.z(tgt[9], m_bit)
    carries = [tgt[0]]
    for i in range(1, 8):
        a, b, cc = src[i], tgt[i], carries[-1]
        t = c.alloc(1)[0]
        c.cx(cc, a, m_bit); c.cx(cc, b, m_bit)
        c.cand_compute(a, b, t, m_bit)
        c.cx(cc, t, m_bit)
        c.cx(cc, b, m_bit); c.cx(cc, a, m_bit)
        carries.append(t)
    c8, b8 = carries[-1], tgt[8]
    c.z(c8, m_bit)
    c.x(c8, m_bit)
    c.cz(c8, b8, m_bit)
    c.x(c8, m_bit)
    for i in range(7, 0, -1):
        a, b, cc, t = src[i], tgt[i], carries[i - 1], carries[i]
        c.cx(cc, a, m_bit); c.cx(cc, b, m_bit)
        c.cx(cc, t, m_bit)
        c.cand_erase(a, b, t, m_bit)
        c.free_([t])
        c.cx(cc, b, m_bit); c.cx(cc, a, m_bit)


def build_and_verify_collapsed_nr_step(total_width=56):
    """Build ONE complete reversible Collapsed 2-Digit Non-Restoring step on Tape & Sim.
    Assumes diff = d ^ (3*d) bits [2..10] are precomputed ONCE outside the loop (cost 8 T once, +9 qubits!).

    Wires:
      R[0..11]:   12-bit signed input residual in [-4d, 4d-1], s1 = R[11]
      v[0..6]:    7-bit divisor parameter (d = [1, v0..v6, 1])
      diff[0..8]: 9-bit precomputed (d ^ 3d)[2..10]
      After step:
        R[0..9]:  10-bit signed R2 = R - (2*sigma1 + sigma2)*d in [-d, d-1]
        R[10]:    s2 = [R1 < 0] (exact fusion36 second sign bit — ZERO conversion cost!)
        R[11]:    s1 = [R  < 0] (exact fusion36 first sign bit!)
    """
    c = Tape(total_width)
    R = list(range(12))
    v = list(range(12, 19))
    diff = list(range(19, 28))  # (d ^ 3d)[2..10]
    c.free = list(range(total_width - 1, 27, -1))
    c.live = 28
    c.peak = 28

    s1 = R[11]
    src_d = [ONE] + v + [ONE, None]

    # --- 1) Compare R[1..10] with ±d (framed by s1) to compute s2 onto fresh wire s2_w (8.0 T fwd, 3.5 T rev!) ---
    c.tag("CNR_SELECT")
    st_sel = len(c.ops)
    s2_w = c.alloc(1)[0]
    # Frame R[1..10] by s1 (flip if s1 == 0)
    for w in R[1:11]:
        c.xor(w, ONE, s1)
    emit_gidney_compare_top_carry(c, src_d, R[1:11], s2_w)
    # Unframe: remember output bit s2 = (framed_sum_9) ^ (~s1)
    c.xor(s2_w, ONE, s1)
    for w in R[1:11]:
        c.xor(w, ONE, s1)
    # Install optimal 3.5-T HMR reverse for s2_w!
    def undo_select():
        m_s2 = c.hmr(s2_w)
        c.free_([s2_w])
        # s2 = (1 ^ s1) ^ (framed_tgt[9] ^ c9)
        c.neg(m_s2); c.z(s1, m_s2)
        for w in R[1:11]:
            c.xor(w, ONE, s1)
        emit_gidney_compare_phase_repay(c, src_d, R[1:11], m_s2)
        for w in R[1:11]:
            c.xor(w, ONE, s1)
    c.install(st_sel, undo_select)
    t_sel_fwd = c.toffolis_exp(c.ops[st_sel:])
    t_sel_rev = c.toffolis_exp(c.rev(c.ops[st_sel:]))

    # --- 2) Form m = 1 ^ s1 ^ s2_w (on s2_w temporarily!) and M[0..10] = d ^ (m & (d^3d)) ---
    #   M[0] = ONE (0 T)
    #   M[1] = v0 ^ m (0 T! Wait: compute onto 1 clean wire or XOR m into v0 temporarily!)
    #   M[2..10] = d[i] ^ (m & diff[i-2]) -> 9 ANDs (erased in 0 T!)
    c.tag("CNR_MUX_ADD")
    c.xor(s2_w, ONE, s1)  # now s2_w holds m = 1 ^ s1 ^ s2

    st_mux = len(c.ops)
    M_hi = c.alloc(9)  # M[2..10]
    for idx in range(9):
        c.and_compute(s2_w, diff[idx], M_hi[idx])
        if idx < 6:
            c.cx(v[idx + 1], M_hi[idx])   # d[2..7] = v[1..6]
        elif idx == 6:
            c.x(M_hi[idx])                # d[8] = ONE
        # d[9] = 0, d[10] = 0
    t_mux_fwd = c.toffolis_exp(c.ops[st_mux:])

    # Temporarily transform v[0] -> v[0] ^ m = M[1] (0 T!)
    c.cx(s2_w, v[0])
    M_src = [ONE, v[0]] + M_hi

    # --- 3) Single 11-bit framed addition: R[0..10] += (2*s1 - 1) * M[0..10] ---
    st_add = len(c.ops)
    row(c, s1, M_src, R[0:11])
    t_add_fwd = c.toffolis_exp(c.ops[st_add:])
    t_add_rev = c.toffolis_exp(c.rev(c.ops[st_add:]))

    # Restore v[0] and erase M_hi (0 T!)
    c.cx(s2_w, v[0])
    for idx in range(8, -1, -1):
        if idx < 6:
            c.cx(v[idx + 1], M_hi[idx])
        elif idx == 6:
            c.x(M_hi[idx])
        c.and_erase(s2_w, diff[idx], M_hi[idx])

    # Restore s2_w = s2
    c.xor(s2_w, ONE, s1)

    # Clear sign-extension bit R[10] (which equals R[9] since R2 in [-d, d-1]!) and SWAP s2_w into R[10], freeing s2_w!
    c.cx(R[9], R[10])
    c.swap(R[10], s2_w)
    c.free_([s2_w])

    fwd_ops = list(c.ops)
    rev_ops = c.rev(fwd_ops)

    # --- Verify on Sim across 4096 random inputs ---
    rng = np.random.default_rng(31415)
    N = 4096
    vs = rng.integers(0, 128, N, dtype=np.int64)
    ds = 257 + 2 * vs
    diffs = (ds ^ (3 * ds)) >> 2
    Rs = np.array([rng.integers(-4 * int(d), 4 * int(d)) for d in ds], dtype=np.int64)

    sim = K.Sim(N, total_width)
    sim.set_word(R, Rs & ((1 << 12) - 1))
    sim.set_word(v, vs)
    sim.set_word(diff, diffs)
    init_q = sim.q.copy()

    sim.run(fwd_ops)
    s1_ref = (Rs < 0).astype(np.int64)
    R1_ref = Rs - (1 - 2 * s1_ref) * (2 * ds)
    s2_ref = (R1_ref < 0).astype(np.int64)
    R2_ref = R1_ref - (1 - 2 * s2_ref) * ds

    got_R2 = sim.get_word(R[:10])
    got_R2 = np.where(got_R2 >= 512, got_R2 - 1024, got_R2)
    assert np.array_equal(got_R2, R2_ref), "R2 mismatch"
    assert np.array_equal(sim.q[R[10]].astype(np.int64), s2_ref), "s2 mismatch"
    assert np.array_equal(sim.q[R[11]].astype(np.int64), s1_ref), "s1 mismatch"
    assert np.all(sim.q[28:] == 0), "Scratch not clean after forward!"

    sim.run(rev_ops)
    assert np.array_equal(sim.q, init_q), "State not restored after reverse!"
    assert np.all(sim.sign == 0), f"Phase errors after reverse: {int(np.sum(sim.sign))}"

    fwd_tot = c.toffolis_exp(fwd_ops)
    rev_tot = c.toffolis_exp(rev_ops)
    return {
        "width_cap": total_width,
        "peak_qubits": c.peak,
        "precompute_3d_once_T": 8.0,
        "precompute_diff_extra_qubits": 9,
        "select_s2_fwd_T": t_sel_fwd,
        "select_s2_rev_hmr_T": t_sel_rev,
        "mux_M_fwd_T": t_mux_fwd,
        "adder_11b_fwd_T": t_add_fwd,
        "adder_11b_rev_T": t_add_rev,
        "step_fwd_total_T": fwd_tot,
        "step_rev_total_T": rev_tot,
        "step_total_T": fwd_tot + rev_tot,
        "conversion_cost_T": 0.0,
        "samples_verified": N,
        "fwd_errors": 0,
        "rev_state_errors": 0,
        "rev_phase_errors": 0,
    }


def prove_algebraic_degree_and_rank_bounds():
    """Machine-checked circuit-independent lower bounds via exact ANF (Mobius transform)
    and GF(2) multiplicative complexity!

    1) Fix v = 85 (d = 427 = 0b110101011, arbitrary fixed odd divisor) and s1 = 0 (R in [0, 4d-1]).
       Compute exact ANF over the 11-bit subcube R[0..10] (Wait: R in [0, 1707] < 2048; even better,
       evaluate over ALL 2^11 = 2048 values of R[0..10] with wrap mod 2048 or valid subcube [0, 1023]
       with R[10]=0? Wait: on [0, 1023] (10 bits), R < 2d=854 happens for 854/1024 and R >= 854 for 170/1024!
       Even better: use the 11-bit subcube with s1=0, R in [0, 2047] — Wait: for d=511 (v=127), 4*511 = 2044,
       or for ANY fixed d, take a 10-bit subcube R = base + x (x in 0..1023) contained strictly inside [0, 4d-1]!)
    """
    def anf_degree(truth_table_1d):
        """Exact Mobius transform over GF(2)^n returning (max_degree, num_max_deg_monomials)."""
        f = truth_table_1d.astype(np.uint8).copy()
        n = int(round(np.log2(len(f))))
        assert (1 << n) == len(f)
        for i in range(n):
            step = 1 << i
            f = f.reshape(-1, 2, step)
            f[:, 1, :] ^= f[:, 0, :]
            f = f.reshape(-1)
        idx = np.flatnonzero(f)
        if len(idx) == 0:
            return 0, 0
        # popcount
        degs = np.array([int(x).bit_count() for x in idx], dtype=np.int64)
        mx = int(degs.max())
        return mx, int(np.sum(degs == mx))

    # --- Bound A: Exact ANF degree of s2 and R2[9] on a 100%-legal subcube of (R[0..9], v[0..6])! ---
    # Fix s1 = 0, R[10] = 0 -> R in [0, 1023], which is ALWAYS strictly inside [0, 4*d - 1]
    # for EVERY d in [257, 511] (since 4*257 - 1 = 1027 >= 1023!!)!
    # That means ALL 2^17 = 131,072 inputs (R[0..9], v[0..6]) with s1=0, R[10]=0 are 100% LEGAL!
    N_sub = 1 << 17
    idx = np.arange(N_sub, dtype=np.int64)
    R_sub = idx & 1023           # 10 bits: R[0..9]
    v_sub = (idx >> 10) & 127    # 7 bits:  v[0..6]
    d_sub = 257 + 2 * v_sub
    # Exact 2 non-restoring steps from s1 = 0:
    R1 = R_sub - 2 * d_sub
    s2 = (R1 < 0).astype(np.uint8)
    R2 = R1 - (1 - 2 * s2.astype(np.int64)) * d_sub
    R2_bits = [((R2 >> k) & 1).astype(np.uint8) for k in range(10)]

    deg_s2, cnt_s2 = anf_degree(s2)
    deg_R2 = [anf_degree(R2_bits[k])[0] for k in range(10)]

    # Also test WITH s1 free (18-bit subcube: R[0..9], v[0..6], s1, where s1=1 sets R = R_sub - 1024 in [-1024, -1],
    # which is ALSO 100% legal for EVERY d in [257, 511] since -4*257 = -1028 <= -1024!!):
    N_sub18 = 1 << 18
    idx18 = np.arange(N_sub18, dtype=np.int64)
    R10 = idx18 & 1023
    v7 = (idx18 >> 10) & 127
    s1_b = (idx18 >> 17) & 1
    R_s = np.where(s1_b == 1, R10 - 1024, R10)
    d_s = 257 + 2 * v7
    R1_18 = R_s - (1 - 2 * s1_b) * (2 * d_s)
    s2_18 = (R1_18 < 0).astype(np.uint8)
    R2_18 = R1_18 - (1 - 2 * s2_18.astype(np.int64)) * d_s
    deg_s2_18, _ = anf_degree(s2_18)
    deg_R2_18 = [anf_degree(((R2_18 >> k) & 1).astype(np.uint8))[0] for k in range(10)]

    # --- Bound B: Exact GF(2) rank of quadratic multiple bits for SRT (e1*d + e2*2d) and NR (m*(d^3d)) ---
    # Over all (e1, e2, v0..v6) with e1&e2=0 (3 * 128 = 384 states):
    states_srt = []
    for e1v, e2v in ((0, 0), (1, 0), (0, 1)):
        for vv in range(128):
            states_srt.append((e1v, e2v, vv))
    # Build affine basis (1, e1, e2, v0..v6) and outputs A[1..8]
    def gf2_rank_mod_affine(input_cols, output_cols):
        def pack(col):
            x = 0
            for i, b in enumerate(col):
                if b:
                    x |= 1 << i
            return x
        basis = {}
        def insert(w):
            while w:
                p = w.bit_length() - 1
                if p not in basis:
                    basis[p] = w
                    return True
                w ^= basis[p]
            return False
        for c_in in input_cols:
            insert(pack(c_in))
        added = 0
        for c_out in output_cols:
            if insert(pack(c_out)):
                added += 1
        return added

    in_srt = [[1] * len(states_srt), [x[0] for x in states_srt], [x[1] for x in states_srt]] + [
        [(x[2] >> j) & 1 for x in states_srt] for j in range(7)
    ]
    out_srt = []
    for bit in range(1, 9):
        col = []
        for e1v, e2v, vv in states_srt:
            dv = 257 + 2 * vv
            Av = e1v * dv + e2v * (2 * dv)
            col.append((Av >> bit) & 1)
        out_srt.append(col)
    rank_srt_mult = gf2_rank_mod_affine(in_srt, out_srt)

    # Similarly for NR multiple M = d ^ (m & (d^3d)) over (m in {0,1}, v in 0..127) -> 256 states:
    states_nr = [(mv, vv) for mv in (0, 1) for vv in range(128)]
    in_nr = [[1] * 256, [x[0] for x in states_nr]] + [[(x[1] >> j) & 1 for x in states_nr] for j in range(7)]
    out_nr = []
    for bit in range(11):
        col = []
        for mv, vv in states_nr:
            dv = 257 + 2 * vv
            Mv = (3 * dv) if mv else dv
            col.append((Mv >> bit) & 1)
        out_nr.append(col)
    rank_nr_mult = gf2_rank_mod_affine(in_nr, out_nr)

    # Similarly for Svoboda-Tung K=12 multiple q4 * eps over (e1, e2, v0..v6) -> 384 states:
    from svoboda_tung import svoboda_table_k12
    _, eps_arr = svoboda_table_k12(top_bits=4)
    out_st = []
    for bit in range(9):
        col = []
        for e1v, e2v, vv in states_srt:
            em = abs(int(eps_arr[vv]))
            Av = e1v * em + e2v * (2 * em)
            col.append((Av >> bit) & 1)
        out_st.append(col)
    rank_st_mult = gf2_rank_mod_affine(in_srt, out_st)

    return {
        "subcube_17b_legal_all_d": {
            "deg_s2": deg_s2,
            "min_ANDs_for_s2_from_degree": deg_s2 - 1,
            "deg_R2_bits_0_to_9": deg_R2,
            "max_deg_R2": max(deg_R2),
            "min_ANDs_for_R2_from_degree": max(deg_R2) - 1,
        },
        "subcube_18b_with_s1_legal_all_d": {
            "deg_s2": deg_s2_18,
            "deg_R2_bits_0_to_9": deg_R2_18,
            "max_deg_R2": max(deg_R2_18),
            "min_ANDs_for_R2_from_degree": max(deg_R2_18) - 1,
        },
        "gf2_nonlinear_rank_multiple_formation": {
            "SRT_e1d_plus_e2_2d_min_ANDs": rank_srt_mult,
            "NR_m_select_d_vs_3d_min_ANDs": rank_nr_mult,
            "SvobodaTung_K12_e1eps_plus_e2_2eps_min_ANDs": rank_st_mult,
        },
    }


def main():
    cnr = build_and_verify_collapsed_nr_step(total_width=56)
    print("=== 1. EXECUTABLE GATE-LEVEL COLLAPSED 2-DIGIT NON-RESTORING STEP (Tape + Sim) ===")
    print(json.dumps(cnr, indent=2))

    bnds = prove_algebraic_degree_and_rank_bounds()
    print("\n=== 2. MACHINE-CHECKED ALGEBRAIC DEGREE & GF(2) RANK LOWER BOUNDS ===")
    print(json.dumps(bnds, indent=2))

    out = {"collapsed_nr_step": cnr, "algebraic_bounds": bnds}
    Path(__file__).with_name("collapsed_nr_results.json").write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
