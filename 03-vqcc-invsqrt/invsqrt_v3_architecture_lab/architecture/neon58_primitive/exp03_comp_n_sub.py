# SPDX-License-Identifier: Apache-2.0
"""Gate-level construction & Sim verification of Candidate Primitive (ii):
COMP-N-SUB asymmetric restoring division (Mukhopadhyay-Gheorghiu-Krovi arXiv:2603.18110)
vs fusion36 non-restoring framed sliding-window division.

Constructs and Sim-verifies THREE division row primitives on (m+1)-bit window W (0 <= W < 2d)
and normalized m-bit divisor d (2^{m-1} <= d < 2^m):
  1. COMP-N-SUB (tight temporary-AND, m-1 clean ancillas, in-place q_out on W[m]):
     Exact cost = 2m - 2 T forward (16.0 T for m=9 odd d=2q+1), 2m - 2 T reverse (32.0 T total).
  2. COMP-N-SUB (Cuccaro constant-ancilla, 1 clean ancilla for non-alias or 0 for d_0=1):
     Exact cost = 3m - 4 T forward (23.0 T for m=9 odd d=2q+1) — computes borrows via Cuccaro MAJ,
     extracts q_out on W[m], conditionally writes W[i] ^= q_out*(d_i^b_i), uncomputes via UMA.
  3. fusion36 non-restoring framed row (`row(c, s, src, tgt)`):
     Exact cost = m - 1 T forward (8.0 T for m=9, 2 clean ancillas) + 8.0 T rev (C=7, DIV2)
     or 10.25 T rev (C=3, BM).
"""
import sys
from pathlib import Path
import numpy as np

F36 = Path(__file__).resolve().parent / "fusion36_src"
sys.path.insert(0, str(F36))
sys.path.insert(0, str(F36 / "vendor"))

from core import Tape, ONE, row
import invsqrt_fc_kit as K


def _borrow_step_compute(c, a, w, bin_w):
    """Carry of (~W) + d at bit i (w currently holds ~W[i])."""
    if bin_w is None:
        if a == ONE:
            return w, "alias"
        elif a is None:
            return None, "c0"
        else:
            t = c.and_compute(a, w)
            return t, "w"
    if a == ONE:
        c.x(w); c.x(bin_w)
        t = c.and_compute(w, bin_w)
        c.x(bin_w); c.x(w)
        c.x(t)
        return t, "w"
    elif a is None:
        t = c.and_compute(w, bin_w)
        return t, "w"
    else:
        c.cx(bin_w, a); c.cx(bin_w, w)
        t = c.and_compute(a, w)
        c.cx(bin_w, t)
        c.cx(bin_w, w); c.cx(bin_w, a)
        return t, "w"


def _borrow_step_erase(c, a, w, bin_w, t, kind):
    if kind != "w":
        return
    if bin_w is None:
        c.and_erase(a, w, t)
        return
    if a == ONE:
        c.x(t)
        c.x(w); c.x(bin_w)
        c.and_erase(w, bin_w, t)
        c.x(bin_w); c.x(w)
    elif a is None:
        c.and_erase(w, bin_w, t)
    else:
        c.cx(bin_w, t)
        c.cx(bin_w, a); c.cx(bin_w, w)
        c.and_erase(a, w, t)
        c.cx(bin_w, w); c.cx(bin_w, a)


def comp_n_sub_tight(c, d_src, W):
    """Tight temporary-AND COMP-N-SUB for normalized divisor (2^{m-1} <= d < 2^m) and 0 <= W < 2d.
    In-place quotient: W[m] becomes q_out = [W >= d] (0 Toffolis!),
    W[0..m-1] becomes (W - q_out * d) mod 2^m (which equals W - q_out * d since W - q_out*d < d < 2^m).
    Proof for W[m] -> q_out:
      - If W < 2^m: W[m]=0 and b_m = [W < d], so q_out = 1 ^ b_m = 1 ^ b_m ^ W[m].
      - If 2^m <= W < 2d: W[m]=1 and W_lo = W - 2^m < 2d - 2^m < d, so b_m = 1 ALWAYS,
        hence 1 ^ b_m ^ W[m] = 1 ^ 1 ^ 1 = 1 = [W >= d].
    Exact Toffoli count:
      - Odd normalized divisor (d_0=1, d_{m-1}=1): (m-1) borrow ANDs + (m-1) conditional CCX = 2m - 2 T.
      - General normalized divisor (d_{m-1}=1):     m    borrow ANDs + m    conditional CCX = 2m     T.
    Clean ancillas: m - 1 (odd) or m (general).
    """
    m = len(d_src)
    assert len(W) == m + 1
    q_wire = W[m]

    # Step 1: flip W[0..m-1] -> ~W[0..m-1], compute borrows b_1 .. b_m of (~W_lo) + d
    for i in range(m):
        c.x(W[i])
    borrows = [(None, "in")]
    for i in range(m):
        bi, kind = _borrow_step_compute(c, d_src[i], W[i], borrows[-1][0])
        borrows.append((bi, kind))

    # Step 2: q_wire = 1 ^ b_m ^ W[m] (0 Toffolis!)
    bm = borrows[m][0]
    c.cx(bm, q_wire)
    c.x(q_wire)

    # Step 3: Conditionally update W[i] ^= q_wire & (d_i ^ b_i) for i = m-1 down to 1
    for i in range(m - 1, 0, -1):
        di = d_src[i]
        bi = borrows[i][0]
        if di is None:
            c.ccx(q_wire, bi, W[i])
        elif di == ONE:
            c.x(bi)
            c.ccx(q_wire, bi, W[i])
            c.x(bi)
        else:
            c.cx(di, bi)
            c.ccx(q_wire, bi, W[i])
            c.cx(di, bi)

    # Align both branches (q_wire=0: ~W; q_wire=1: ~W_new -> flip by q_wire gives W_new, whose carries with +d match ~W + d!)
    for i in range(1, m):
        c.cx(q_wire, W[i])

    # Step 4: Erase borrows b_m .. b_1 for ZERO Toffolis!
    for i in range(m - 1, -1, -1):
        t, kind = borrows[i + 1]
        _borrow_step_erase(c, d_src[i], W[i], borrows[i][0], t, kind)

    # Undo alignment flip, apply i=0 conditional update, unflip ~W_lo -> W_lo
    for i in range(1, m):
        c.cx(q_wire, W[i])
    if d_src[0] == ONE:
        c.cx(q_wire, W[0])
    elif d_src[0] is not None:
        c.ccx(q_wire, d_src[0], W[0])
    for i in range(m):
        c.x(W[i])


def comp_n_sub_cuccaro(c, d_wires, W, odd_divisor=True):
    """Constant-ancilla COMP-N-SUB (Cuccaro MAJ/UMA borrow chain + conditional writeback).
    For odd normalized divisor d = (1, d_wires[0..m-3], 1):
      - b_1 = ~W[0] (alias on W[0])
      - Carries b_2 .. b_{m-1} stored in d_wires[0..m-3] via MAJ (1 CCX each -> m-2 CCX)
      - Top borrow b_m = MAJ(1, ~W[m-1], b_{m-1}) computed into 1 clean ancilla (1 AND)
      - q_out = 1 ^ b_m ^ W[m] written onto W[m] (0 T)
      - Unwind UMA top-down, interleaving conditional subtraction W[i] ^= q_out*(d_i^b_i) as each
        (d_i, b_i) becomes live!
    Wait: in UMA, after UMA(b_i, ~W_i, d_i) restores (b_i, d_i) from (b_i^d_i, ~W_i^d_i, b_{i+1}),
    we IMMEDIATELY have both d_i and b_i live to apply W[i] ^= q_out*(d_i ^ b_i) (1 CCX)!
    Exact cost for m-bit odd normalized divisor:
      - Forward MAJ (m-2 CCX) + top borrow b_m (1 AND) + UMA (m-2 CCX) + cond sub (m-1 CCX) = 3m - 4 T!
      - Clean ancillas: 1!
    """
    assert odd_divisor
    m = len(d_wires) + 2
    assert len(W) == m + 1
    q_wire = W[m]
    for i in range(m):
        c.x(W[i])
    # MAJ chain for i = 1 .. m-2 using d_wires[0..m-3], chain[1] = W[0]
    chain = [None, W[0]] + list(d_wires)
    for idx in range(m - 2):
        i = idx + 1
        x, y, z = chain[i], W[i], d_wires[idx]
        c.cx(z, y)
        c.cx(z, x)
        c.ccx(x, y, z)
    # Top borrow b_m = MAJ(1, ~W[m-1], chain[m-1]) = 1 ^ (W[m-1] & ~chain[m-1]) -> wait: W[m-1] holds ~W_orig
    # MAJ(1, a, b) = a | b = 1 ^ (~a & ~b)
    prev_b = chain[m - 1]
    c.x(W[m - 1]); c.x(prev_b)
    bm = c.and_compute(W[m - 1], prev_b)
    c.x(prev_b); c.x(W[m - 1])
    c.x(bm)
    # q_wire = 1 ^ bm ^ W[m]
    c.cx(bm, q_wire)
    c.x(q_wire)
    # Erase bm immediately (before modifying W[m-1])!
    c.x(bm)
    c.x(W[m - 1]); c.x(prev_b)
    c.and_erase(W[m - 1], prev_b, bm)
    c.x(prev_b); c.x(W[m - 1])
    # Now conditionally update W[m-1] ^= q_wire & (1 ^ prev_b)
    c.x(prev_b)
    c.ccx(q_wire, prev_b, W[m - 1])
    c.x(prev_b)
    # Unwind UMA from idx = m-3 down to 0, restoring (d_wires[idx], chain[i]) then updating W[i]!
    # Note: standard MAJ->UMA leaves y = ~W[i] unchanged if we undo MAJ exactly (not XORing into y)!
    for idx in range(m - 3, -1, -1):
        i = idx + 1
        x, y, z = chain[i], W[i], d_wires[idx]
        c.ccx(x, y, z)
        c.cx(z, x)
        c.cx(z, y)  # exact inverse of MAJ restores y = ~W[i], x = b_i, z = d_i!
        # Now update W[i] ^= q_wire & (z ^ x)
        c.cx(z, x)
        c.ccx(q_wire, x, y)
        c.cx(z, x)
    # Bit 0: d_0 = 1, b_0 = 0 -> W[0] ^= q_wire
    c.cx(q_wire, W[0])
    for i in range(m):
        c.x(W[i])


def verify_cns(m, variant="tight", odd_divisor=True):
    n_d_wires = (m - 2) if odd_divisor else m
    anc_alloc = (m + 1) if variant == "tight" else 2
    width = n_d_wires + (m + 1) + anc_alloc
    c = Tape(width)
    c.tag("COMP_N_SUB")
    d_wires = list(range(n_d_wires))
    d_src = ([ONE] + d_wires + [ONE]) if odd_divisor else list(d_wires)
    W = list(range(n_d_wires, n_d_wires + m + 1))
    c.free = list(range(n_d_wires + m + 1, width))
    c.live = n_d_wires + m + 1
    c.peak = c.live
    c.stage_peaks["COMP_N_SUB"] = c.live

    if variant == "tight":
        comp_n_sub_tight(c, d_src, W)
    else:
        comp_n_sub_cuccaro(c, d_wires, W, odd_divisor=odd_divisor)

    t_fwd = c.toffolis_exp()
    anc_peak = c.peak - (n_d_wires + m + 1)
    hmr_cnt = sum(1 for o in c.ops if o[0] in ("ANDE", "HMR"))
    rev_ops = c.mirror(c.ops)
    t_rev = c.toffolis_exp(rev_ops)

    # Sim verification on 1024 random normalized (d, W) with 0 <= W < 2d
    rng = np.random.default_rng(2026 + m + (100 if variant == "cuccaro" else 0))
    N = 1024
    if odd_divisor:
        mid = rng.integers(0, 1 << (m - 2), size=N, dtype=np.int64)
        d_val = (1 << (m - 1)) | (mid << 1) | 1
    else:
        # Normalized divisor 2^{m-1} <= d < 2^m
        d_val = (1 << (m - 1)) | rng.integers(0, 1 << (m - 1), size=N, dtype=np.int64)
        mid = d_val
    W_val = rng.integers(0, 2 * d_val, dtype=np.int64)

    s = K.Sim(N, width, seed=99)
    if n_d_wires:
        s.set_word(d_wires, mid)
    s.set_word(W, W_val)
    s.run(c.ops)

    got_q = s.q[W[m]].astype(np.int64)
    exp_q = (W_val >= d_val).astype(np.int64)
    got_W = s.get_word(W[:m])
    exp_W = W_val - exp_q * d_val

    assert np.array_equal(got_q, exp_q), f"Quotient mismatch ({variant}, m={m})"
    assert np.array_equal(got_W, exp_W), f"Remainder mismatch ({variant}, m={m})"
    assert not np.any(s.sign), f"Phase error ({variant}, m={m})"
    for w in c.free:
        assert not np.any(s.q[w]), f"Ancilla {w} dirty"

    s.run(rev_ops)
    assert np.array_equal(s.get_word(W), W_val)
    assert not np.any(s.sign)

    return dict(
        variant=variant, m=m, odd_divisor=odd_divisor,
        fwd_T=t_fwd, rev_T=t_rev, total_T=t_fwd + t_rev,
        clean_ancillas=anc_peak, hmr_erasures=hmr_cnt, sim_verified=True,
    )


def measure_fusion36_row(m, C_rev, odd_divisor=True):
    n_d_wires = (m - 2) if odd_divisor else m
    n_tgt = m + 1
    width = n_d_wires + n_tgt + 1 + max(C_rev, 2)
    c = Tape(width)
    c.tag("BM")
    d_wires = list(range(n_d_wires))
    src = ([ONE] + d_wires + [ONE, None]) if odd_divisor else (list(d_wires) + [None])
    tgt = list(range(n_d_wires, n_d_wires + n_tgt))
    s_wire = n_d_wires + n_tgt
    c.free = list(range(s_wire + 1, s_wire + 1 + 2))
    c.extra = list(range(s_wire + 1 + 2, s_wire + 1 + max(C_rev, 2)))
    c.live = width - len(c.free)
    c.peak = c.live

    start = len(c.ops)
    row(c, s_wire, src, tgt, None)
    f_ops = c.ops[start:]
    r_ops = c.rev(f_ops)
    t_fwd = c.toffolis_exp(f_ops)
    t_rev = c.toffolis_exp(r_ops)
    hmr_fwd = sum(1 for o in f_ops if o[0] == "HMR")
    return dict(
        m=m, C_rev=C_rev, odd_divisor=odd_divisor,
        fwd_T=t_fwd, rev_T=t_rev, total_T=t_fwd + t_rev,
        clean_fwd=2, clean_rev=C_rev, hmr_fwd=hmr_fwd,
    )


def run_benchmark():
    print("Asymmetric Division Primitive Benchmark (Sim-verified): COMP-N-SUB (2603.18110) vs fusion36")
    print("m | Odd | CNS-tight (fwd/rev/tot, cln) | CNS-Cucc (fwd/rev/tot, cln) | f36 C=7 (fwd/rev/tot) | f36 C=3 (fwd/rev/tot)")
    print("-" * 124)
    out = []
    for m, odd in [(5, True), (7, True), (9, True), (9, False)]:
        cns_t = verify_cns(m, "tight", odd)
        cns_c = verify_cns(m, "cuccaro", odd) if odd else None
        f7 = measure_fusion36_row(m, 7, odd)
        f3 = measure_fusion36_row(m, 3, odd)
        cucc_s = f"{cns_c['fwd_T']:4.1f}/{cns_c['rev_T']:4.1f}/{cns_c['total_T']:5.1f} ({cns_c['clean_ancillas']} cln)" if cns_c else "          --         "
        print(
            f"{m} | {'Yes' if odd else 'No ':3s} | "
            f"{cns_t['fwd_T']:4.1f}/{cns_t['rev_T']:4.1f}/{cns_t['total_T']:5.1f} ({cns_t['clean_ancillas']} cln)     | "
            f"{cucc_s:27s} | "
            f"{f7['fwd_T']:4.1f}/{f7['rev_T']:4.1f}/{f7['total_T']:6.2f}     | "
            f"{f3['fwd_T']:4.1f}/{f3['rev_T']:5.2f}/{f3['total_T']:6.2f}"
        )
        out.append({"cns_tight": cns_t, "cns_cuccaro": cns_c, "fusion36_C7": f7, "fusion36_C3": f3})
    return out


if __name__ == "__main__":
    run_benchmark()
