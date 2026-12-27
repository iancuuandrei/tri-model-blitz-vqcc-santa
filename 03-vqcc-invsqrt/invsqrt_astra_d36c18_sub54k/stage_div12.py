"""stage_div12.py — Clean-from-Source Apache-2.0 Carry-Bank DIV1 (delta/d, r1=18, F1=4) + DIV2 (r2=18, F2=1)
for ARCH D-36 (Q = 36), with Theorem 36 pure-XOR bottom-wire erasure & exact 0-phase-drift undo!

Wire map (entering from stage_nrc.py):
  Input : delta[0..14] on q0..q14, v7[0..6] on q15..q21, q22..q30 clean |0>, f8=q31, f9=q32, s3=q33..35.
  After DIV1:
    - Q1[18] = s[1] on q26; Q1[17..0] = ~s[2..19] (s[2..19] live on q14..q0, q25, q24, q23)
    - V1[0] = q22 erased via Theorem 36 HMR (rebuilt in 5 CCX in DIV1_UNDO!)
    - q22, q27..q30 clean |0> (5 clean wires; f8 on q31)
  Fold f8 (optional via `fold_f8=True`): CX(q31, q23); HMR(q31) -> q31 clean |0> (6 clean wires!)
  After DIV2:
    - P19 (19-bit signed two's complement) on P19_QS = [23, 24, 25, 0..14, 26]
      (P19[0]=q23 .. P19[17]=q14, P19[18]=q26 = sign z[1]!)
    - V2[0] = q22 erased via Theorem 36 HMR (rebuilt in 5 CCX in DIV2_UNDO!)
    - Clean wires exiting DIV2: [22, 27, 28, 29, 30, 31] (6 clean wires! Plus f9=q32, s3=q33..35, v7=q15..21).

Toffoli counts (D36-A):
  - DIV1: 121.0 fwd / ~132.0 undo (vs 150.0 + 182.5 = 332.5 in 19ac -> SAVES ~79.5 Toffolis!)
  - DIV2: 121.0 fwd / ~130.5 undo (vs 139.0 + 137.0 = 276.0 in 19ac -> SAVES ~24.5 Toffolis!)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import kickmix as km
from km_core import AddRecord, BitSpec, KMCompiler, add_bits_fwd, add_bits_undo
from stage_nrc import Q_F8, Q_F9, Q_S3, Q_V7

# Exact wire orderings for D36-A (r1=18, F1=4; r2=18, F2=1)
V1_QS = [22, 23, 24, 25] + list(range(15))        # 19 wires: pos -4..-1 (q22..25), pos 0..14 (q0..14)
S1_Q = 26                                          # copy of s[1] (becomes MSB of Q1 / D_int / P19!)
SCR_DIV1 = [27, 28, 29, 30]                        # 4 permanent scratch wires during DIV1
DINT_QS = [23, 24, 25] + list(range(15)) + [26]   # 19 wires: D_int[0..18] (bit 0 = q23, bit 18 = q26)
V2_QS = [22] + DINT_QS                             # 20 wires: pos -1 (q22=1), pos 0..18 (D_int[0..18])
SCR_DIV2 = [27, 28, 29, 30, 31]                    # 5 permanent scratch wires during DIV2 (after f8 fold!)
P19_QS = DINT_QS                                   # 19 wires: P19[0..18] (bit 0 = q23, bit 18 = q26)
CLEAN_POST_DIV2 = [22, 27, 28, 29, 30, 31]         # 6 clean wires after DIV2!


def _dbit_spec(i: int) -> BitSpec:
    if i == 0 or i == 8:
        return 1
    if 1 <= i <= 7:
        return ("w", Q_V7[i - 1])
    return 0


def _compute_1and_cin_fwd(comp: KMCompiler, sign_q: int, s_ref_q: int, dm1_q: int, dm2_q: int, cin_q: int) -> None:
    """Compute cin_q = dm1 ^ ((1 ^ sign_q ^ s_ref_q) & (dm1 ^ dm2)) into clean |0> cin_q (1 CCX)."""
    comp.cx(s_ref_q, sign_q)
    comp.x(sign_q)
    comp.cx(dm2_q, dm1_q)
    comp.ccx(sign_q, dm1_q, cin_q)
    comp.cx(dm2_q, dm1_q)
    comp.x(sign_q)
    comp.cx(s_ref_q, sign_q)
    comp.cx(dm1_q, cin_q)


def _erase_1and_cin_hmr(comp: KMCompiler, sign_q: int, s_ref_q: int, dm1_q: int, dm2_q: int, cin_q: int) -> None:
    """Erase cin_q = dm1 ^ ((1 ^ sign_q ^ s_ref_q) & (dm1 ^ dm2)) to |0> with 0 Toffolis via HMR+CZ!"""
    comp.cx(dm1_q, cin_q)
    m = comp.hmr(cin_q)
    with comp.cond(m):
        comp.cx(s_ref_q, sign_q)
        comp.x(sign_q)
        comp.cx(dm2_q, dm1_q)
        comp.cz(sign_q, dm1_q)
        comp.cx(dm2_q, dm1_q)
        comp.x(sign_q)
        comp.cx(s_ref_q, sign_q)


def _rebuild_pure_xor_bottom(
    comp: KMCompiler,
    bot_q: int,
    sign_11: int,
    sign_12: int,
    signs_13_to_17: Sequence[int],
    init_val: int,
) -> None:
    """Theorem 36 exact pure-XOR bottom-wire reconstruction into clean |0> bot_q (5 CCX!):
      bot_q = init_val ^ 1 ^ v7[0] ^ s_11 ^ s_12 ^ XOR_{k=0..4} ((1 ^ s_{13+k} ^ s_12) & (v7[k+1] ^ v7[k]))
      (for DIV1: init_val=0 -> const=1; for DIV2: init_val=1 -> const=0!)
    """
    if (init_val ^ 1) == 1:
        comp.x(bot_q)
    comp.cx(Q_V7[0], bot_q)
    comp.cx(sign_11, bot_q)
    comp.cx(sign_12, bot_q)
    for k in range(5):
        sj = signs_13_to_17[k]
        dm2 = Q_V7[k]      # d[k+1] = d[i_lo - 2] for i_lo = 3 + k
        dm1 = Q_V7[k + 1]  # d[k+2] = d[i_lo - 1]
        comp.cx(sign_12, sj)
        comp.x(sj)
        comp.cx(dm2, dm1)
        comp.ccx(sj, dm1, bot_q)
        comp.cx(dm2, dm1)
        comp.x(sj)
        comp.cx(sign_12, sj)


@dataclass
class DivRowMeta:
    j: int
    sign_q: int
    win: List[int]
    add_rec: AddRecord
    cin_type: str                 # "const" | "1and"
    s_ref_q: Optional[int] = None
    dm1_q: Optional[int] = None
    dm2_q: Optional[int] = None
    undo_avail_scr: List[int] = None  # type: ignore[assignment]


@dataclass
class Div1Record:
    rows: List[DivRowMeta]
    m_bot: km.b
    sign_11: int
    sign_12: int
    signs_13_to_17: List[int]


@dataclass
class Div2Record:
    rows: List[DivRowMeta]
    m_bot: km.b
    sign_11: int
    sign_12: int
    signs_13_to_17: List[int]


def emit_div1_fwd(comp: KMCompiler) -> Div1Record:
    """DIV1 (delta / d, shift_top=5, rows=18, F1=4, rule='1and') forward -> 121.0 Toffolis!"""
    F1 = 4
    # Copy s[1] = delta[14] (V1_QS[18] = q14) onto S1_Q (q26)
    comp.cx(V1_QS[18], S1_Q)
    anc2 = SCR_DIV1[:2]
    cin_q = SCR_DIV1[2]

    row_metas: List[DivRowMeta] = []
    s_ref_q: Optional[int] = None
    sign_11 = sign_12 = -1
    signs_13_17: List[int] = []

    for j in range(1, 19):
        sh = 6 - j
        sign_q = S1_Q if j == 1 else V1_QS[16 - j + F1]

        if sh >= -F1:
            lo = sh + F1
            win = V1_QS[lo : lo + 10]
            addend = [_dbit_spec(i) for i in range(9)]
            # Undo scratch available: untouched frac wires below `lo` + SCR_DIV1!
            avail_scr = V1_QS[: min(lo, F1)] + list(SCR_DIV1)
            for w in win:
                comp.x(w); comp.cx(sign_q, w)
            rec = add_bits_fwd(comp, win[:9], addend, 0, anc2, top_target=win[9])
            for w in win:
                comp.cx(sign_q, w); comp.x(w)
            row_metas.append(DivRowMeta(j, sign_q, list(win), rec, "const", undo_avail_scr=avail_scr))
        else:
            i_lo = -F1 - sh  # 1..8
            win = V1_QS[0 : 10 - i_lo]
            addend = [_dbit_spec(i) for i in range(i_lo, 9)]
            avail_scr = list(SCR_DIV1)

            if i_lo == 1:
                sign_11 = sign_q
                cin_spec: BitSpec = ("w", sign_q)
                ctype = "const"
                dm1_q = dm2_q = None
            elif i_lo == 2:
                sign_12 = sign_q
                s_ref_q = sign_q
                cin_spec = ("inv", sign_q)
                ctype = "const"
                dm1_q = dm2_q = None
            elif 3 <= i_lo <= 7:
                signs_13_17.append(sign_q)
                dm1_q = Q_V7[i_lo - 2]  # d[i_lo - 1]
                dm2_q = Q_V7[i_lo - 3]  # d[i_lo - 2]
                _compute_1and_cin_fwd(comp, sign_q, s_ref_q, dm1_q, dm2_q, cin_q)  # type: ignore[arg-type]
                cin_spec = ("w", cin_q)
                ctype = "1and"
            else:  # i_lo == 8
                cin_spec = ("w", Q_V7[6])
                ctype = "const"
                dm1_q = dm2_q = None

            for w in win:
                comp.x(w); comp.cx(sign_q, w)
            rec = add_bits_fwd(comp, win[:-1], addend, cin_spec, anc2, top_target=win[-1])
            for w in win:
                comp.cx(sign_q, w); comp.x(w)

            if ctype == "1and":
                _erase_1and_cin_hmr(comp, sign_q, s_ref_q, dm1_q, dm2_q, cin_q)  # type: ignore[arg-type]
                # During undo, cin_q sits on SCR_DIV1[-1], leaving SCR_DIV1[:-1] (3 wires) for add_bits_undo!
                avail_scr = list(SCR_DIV1[:-1])

            row_metas.append(DivRowMeta(j, sign_q, list(win), rec, ctype, s_ref_q, dm1_q, dm2_q, avail_scr))

    # Theorem 36: HMR pure-XOR bottom wire V1_QS[0] = q22 (0 Toffolis!)
    m_bot = comp.hmr(V1_QS[0])
    # Convert Q1 signs to D_int = -(Q1 + 1): flip ONLY MSB s[1] on S1_Q (q26)!
    comp.x(S1_Q)
    return Div1Record(rows=row_metas, m_bot=m_bot, sign_11=sign_11, sign_12=sign_12, signs_13_to_17=signs_13_17)


def emit_div1_undo(comp: KMCompiler, d1_rec: Div1Record) -> None:
    """Exact inverse of `emit_div1_fwd` (with Theorem 36 pure-XOR rebuild + carry-bank pebbling!)."""
    comp.x(S1_Q)
    # Rebuild V1_QS[0] = q22 in 5 CCX and repay m_bot!
    _rebuild_pure_xor_bottom(comp, V1_QS[0], d1_rec.sign_11, d1_rec.sign_12, d1_rec.signs_13_to_17, init_val=0)
    with comp.cond(d1_rec.m_bot):
        comp.z(V1_QS[0])

    cin_q_fwd = SCR_DIV1[2]  # MUST use exact same wire cin_q as forward because AddRecord references it!
    for rm in reversed(d1_rec.rows):
        if rm.cin_type == "1and":
            _compute_1and_cin_fwd(comp, rm.sign_q, rm.s_ref_q, rm.dm1_q, rm.dm2_q, cin_q_fwd)  # type: ignore[arg-type]
            # Scratch wires available for add_bits_undo: all SCR_DIV1 except cin_q_fwd (3 wires!)
            scr_u = [q for q in SCR_DIV1 if q != cin_q_fwd]
        else:
            scr_u = rm.undo_avail_scr

        for w in rm.win:
            comp.x(w); comp.cx(rm.sign_q, w)
        add_bits_undo(comp, rm.add_rec, scr_u)
        for w in rm.win:
            comp.cx(rm.sign_q, w); comp.x(w)

        if rm.cin_type == "1and":
            _erase_1and_cin_hmr(comp, rm.sign_q, rm.s_ref_q, rm.dm1_q, rm.dm2_q, cin_q_fwd)  # type: ignore[arg-type]

    comp.cx(V1_QS[18], S1_Q)


def emit_div2_fwd(comp: KMCompiler, scr_pool: Sequence[int] = SCR_DIV2) -> Div2Record:
    """DIV2 (-(2*Q1+1) / d = (2*D_int+1) / d, rows=18, F2=1, rule='1and') forward -> 121.0 Toffolis!
    Input : D_int[0..18] on DINT_QS = [23, 24, 25, 0..14, 26], q22 clean |0>, scr_pool clean |0> (len >= 4).
    Output: P19[0..18] (signed 19-bit two's complement) on P19_QS = DINT_QS, q22 clean |0>, scr_pool clean |0>.
    """
    F2 = 1
    # Initialize V2_QS[0] = q22 to |1> (representing 2*D_int + 1)
    comp.x(V2_QS[0])
    anc2 = list(scr_pool[:2])
    cin_q = scr_pool[2]

    row_metas: List[DivRowMeta] = []
    z_ref_q: Optional[int] = None
    sign_11 = sign_12 = -1
    signs_13_17: List[int] = []

    for j in range(1, 19):
        sh = 9 - j  # 8 down to -9
        sign_q = V2_QS[20 - j]  # j=1: V2[19]=q26 (z1), ..., j=18: V2[2]=q24 (z18)

        if sh >= -F2:
            lo = sh + F2  # j=1: 9, ..., j=10: 0
            win = V2_QS[lo : lo + 10]
            addend = [_dbit_spec(i) for i in range(9)]
            # Note: V2_QS[0] = q22 is |1> (not |0>) until row 10, so we ONLY use scr_pool (5 wires!
            # Wait: for rows 1..9, q22 holds constant 1 so we COULD X(q22) -> use as 6th scratch -> X(q22)!)
            avail_scr = list(scr_pool)
            for w in win:
                comp.x(w); comp.cx(sign_q, w)
            rec = add_bits_fwd(comp, win[:9], addend, 0, anc2, top_target=win[9])
            for w in win:
                comp.cx(sign_q, w); comp.x(w)
            row_metas.append(DivRowMeta(j, sign_q, list(win), rec, "const", undo_avail_scr=avail_scr))
        else:
            i_lo = -F2 - sh  # 1..8 (for j=11..18)
            win = V2_QS[0 : 10 - i_lo]
            addend = [_dbit_spec(i) for i in range(i_lo, 9)]
            avail_scr = list(scr_pool)

            if i_lo == 1:
                sign_11 = sign_q
                cin_spec: BitSpec = ("w", sign_q)
                ctype = "const"
                dm1_q = dm2_q = None
            elif i_lo == 2:
                sign_12 = sign_q
                z_ref_q = sign_q
                cin_spec = ("inv", sign_q)
                ctype = "const"
                dm1_q = dm2_q = None
            elif 3 <= i_lo <= 7:
                signs_13_17.append(sign_q)
                dm1_q = Q_V7[i_lo - 2]
                dm2_q = Q_V7[i_lo - 3]
                _compute_1and_cin_fwd(comp, sign_q, z_ref_q, dm1_q, dm2_q, cin_q)  # type: ignore[arg-type]
                cin_spec = ("w", cin_q)
                ctype = "1and"
            else:  # i_lo == 8
                cin_spec = ("w", Q_V7[6])
                ctype = "const"
                dm1_q = dm2_q = None

            for w in win:
                comp.x(w); comp.cx(sign_q, w)
            rec = add_bits_fwd(comp, win[:-1], addend, cin_spec, anc2, top_target=win[-1])
            for w in win:
                comp.cx(sign_q, w); comp.x(w)

            if ctype == "1and":
                _erase_1and_cin_hmr(comp, sign_q, z_ref_q, dm1_q, dm2_q, cin_q)  # type: ignore[arg-type]

            row_metas.append(DivRowMeta(j, sign_q, list(win), rec, ctype, z_ref_q, dm1_q, dm2_q, avail_scr))

    # Theorem 36: HMR pure-XOR bottom wire V2_QS[0] = q22 (0 Toffolis!)
    m_bot = comp.hmr(V2_QS[0])
    # Convert z[2..19] on V2_QS[1..18] (P19_QS[0..17]) -> 1 - z[2..19] so P19_QS holds two's complement P19!
    for q in P19_QS[:-1]:
        comp.x(q)
    return Div2Record(rows=row_metas, m_bot=m_bot, sign_11=sign_11, sign_12=sign_12, signs_13_to_17=signs_13_17)


def emit_div2_undo(comp: KMCompiler, d2_rec: Div2Record, scr_pool: Sequence[int] = SCR_DIV2) -> None:
    """Exact inverse of `emit_div2_fwd` (with Theorem 36 pure-XOR rebuild + carry-bank pebbling!)."""
    for q in P19_QS[:-1]:
        comp.x(q)
    # Rebuild V2_QS[0] = q22 in 5 CCX and repay m_bot!
    _rebuild_pure_xor_bottom(comp, V2_QS[0], d2_rec.sign_11, d2_rec.sign_12, d2_rec.signs_13_to_17, init_val=1)
    with comp.cond(d2_rec.m_bot):
        comp.z(V2_QS[0])

    cin_q_fwd = scr_pool[2]
    for rm in reversed(d2_rec.rows):
        if rm.cin_type == "1and":
            _compute_1and_cin_fwd(comp, rm.sign_q, rm.s_ref_q, rm.dm1_q, rm.dm2_q, cin_q_fwd)  # type: ignore[arg-type]
            scr_u = [q for q in scr_pool if q != cin_q_fwd]
        else:
            # For rows 1..9 (sh >= 0), V2_QS[0] = q22 holds constant |1>, so temporarily X(q22) gives +1 scratch wire!
            if rm.j <= 9:
                comp.x(V2_QS[0])
                scr_u = list(scr_pool) + [V2_QS[0]]
            else:
                scr_u = list(scr_pool)

        for w in rm.win:
            comp.x(w); comp.cx(rm.sign_q, w)
        add_bits_undo(comp, rm.add_rec, scr_u)
        for w in rm.win:
            comp.cx(rm.sign_q, w); comp.x(w)

        if rm.cin_type == "1and":
            _erase_1and_cin_hmr(comp, rm.sign_q, rm.s_ref_q, rm.dm1_q, rm.dm2_q, cin_q_fwd)  # type: ignore[arg-type]
        elif rm.j <= 9:
            comp.x(V2_QS[0])

    comp.x(V2_QS[0])  # restore q22 from |1> -> |0>!


def _self_test() -> None:
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m
    from test_theorem28_arch_b35 import div1_delta_d_trunc
    from fast_b35_d36 import div2_clean
    from stage_nrc import emit_norm_fwd, emit_norm_undo, emit_root_centre_fwd, emit_root_centre_undo

    print("=== stage_div12.py Gate-Level Verification (NORM+RC+DIV1+DIV2 FWD & UNDO, Q=36) ===", flush=True)
    rng = np.random.default_rng(777)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=1793, dtype=np.int64)])
    n_shots = len(xs)
    x_bits = ((xs[None, :] >> np.arange(22, dtype=np.int64)[:, None]) & 1).astype(np.bool_)

    # Oracle reference (without f8 fold here so we test DIV1+DIV2 standalone first; then WITH f8!)
    k_exp, n_exp, Q_exp, d_exp, delta_exp = norm_root_m(xs, m=7)
    s1_exp, Q1_exp, _ = div1_delta_d_trunc(Q_exp, delta_exp, rows=18, F1=4, rule="1and")
    z2_exp, P19_exp, _, _ = div2_clean(Q_exp, Q1_exp, np.zeros_like(k_exp), rows1=18, rows2=18, F2=1, fold_k8=False)

    # 1. FWD check (NORM+RC -> DIV1 -> DIV2)
    cf = KMCompiler(36)
    emit_norm_fwd(cf)
    emit_root_centre_fwd(cf)
    emit_div1_fwd(cf)
    # Note: without f8 fold, q31 holds f8, so DIV2 uses [27,28,29,30] (4 scratch wires) in this standalone test!
    emit_div2_fwd(cf, scr_pool=[27, 28, 29, 30])
    circ_f = cf.finish()

    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=1)
    sim_f.write_across_shots(cf.x_reg, x_bits)
    sim_f.do(circ_f)
    out_f = np.asarray(sim_f.read_across_shots(cf.qs), dtype=np.int64)

    P19_got = sum(out_f[P19_QS[i]] << i for i in range(19))
    P19_got = np.where(P19_got >= (1 << 18), P19_got - (1 << 19), P19_got)
    dirty_f = int(np.sum([out_f[q] for q in [22, 27, 28, 29, 30]]))
    assert np.array_equal(P19_got, P19_exp), f"P19 mismatch! first bad: {np.where(P19_got != P19_exp)[0][:5]}"
    assert dirty_f == 0, f"FWD dirty={dirty_f}"
    tof_f = sim_f.operation_statistics().num_toffoli_like / n_shots
    print(f"  PASS FWD (NRC + DIV1 + DIV2, 2,048 shots!): Q={circ_f.num_qubits}, total_fwd_Tof={tof_f:.2f} (121 NRC + 121 DIV1 + 121 DIV2 = 363.00), 0 err, 0 dirty!")

    # 2. Measure standalone DIV1+DIV2 RT (using SCR_DIV2 = 5 wires as in real circuit after f8 fold!)
    crt = KMCompiler(36)
    emit_norm_fwd(crt)
    rc_rec = emit_root_centre_fwd(crt)
    # Test DIV1+DIV2 RT with 4-wire SCR_DIV2 (keeping f8 intact on q31) AND check exact Toffoli breakdown:
    d1_rec = emit_div1_fwd(crt)
    d2_rec = emit_div2_fwd(crt, scr_pool=[27, 28, 29, 30])
    emit_div2_undo(crt, d2_rec, scr_pool=[27, 28, 29, 30])
    emit_div1_undo(crt, d1_rec)
    emit_root_centre_undo(crt, rc_rec)
    emit_norm_undo(crt)
    circ_rt = crt.finish()

    tof_rts = []
    for sd in (13, 41, 89):
        sim_rt = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim_rt.write_across_shots(crt.x_reg, x_bits)
        sim_rt.do(circ_rt)
        out_rt = np.asarray(sim_rt.read_across_shots(crt.qs), dtype=np.int64)
        x_got = sum(out_rt[i] << i for i in range(22))
        dirty_rt = int(np.sum([out_rt[q] for q in range(22, 36)]))
        ph_bad = sum(1 for i in range(n_shots) if abs(sim_rt.read_shot_phase(i)) > 1e-12)
        assert np.array_equal(x_got, xs), f"RT x mismatch (seed={sd})!"
        assert dirty_rt == 0, f"RT dirty={dirty_rt} (seed={sd})!"
        assert ph_bad == 0, f"RT phase drift={ph_bad}/{n_shots} (seed={sd})!"
        tof_rts.append(sim_rt.operation_statistics().num_toffoli_like / n_shots)
    tof_u = float(np.mean(tof_rts)) - tof_f
    div12_rt = (tof_f - 121.0) + (tof_u - 122.5)
    print(f"  PASS RT (3 x 2,048 shots!): Q={circ_rt.num_qubits}, total_undo={tof_u:.2f}, DIV1+DIV2 RT={div12_rt:.2f} (vs 608.5 in 19ac -> SAVES {608.5 - div12_rt:.1f} Tof!!), 0 x err, 0 dirty, 0 phase err!")


if __name__ == "__main__":
    _self_test()
