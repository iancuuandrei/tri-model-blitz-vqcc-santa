"""stage_div12_b18.py — Clean-from-Source Apache-2.0 Carry-Bank DIV1 (r1=18, F1=5, 1and, Theorem 39 2-bit rebuild!)
+ DIV2 (r2=18, F2=1, 1and, Theorem 36 1-bit rebuild!) for ARCH D36-B18 (Q = 36).

Wire map (entering from stage_nrc.py):
  Input : delta[0..14] on q0..q14, v7[0..6] on q15..q21, q22..q30 clean |0>, f8=q31, f9=q32, s3=q33..q35.
  After DIV1:
    - D_int[0..18] on DINT_QS = [24, 25, 26, 0..14, 27] (19 wires: bit 0 = q24, bit 18 = q27 = 1 - s[1]!)
    - V1[0]=q22, V1[1]=q23 erased via Theorem 39 HMR (rebuilt in 12 Tof in DIV1_UNDO!)
    - Clean wires: [22, 23, 28, 29, 30] (5 clean wires; f8 on q31)
  Fold f8 (between DIV1 and DIV2): CX(q31, q24); HMR(q31) -> q31 clean |0> (6 clean wires!)
  After DIV2:
    - P19[0..18] (signed 19-bit two's complement) on P19_QS = DINT_QS = [24, 25, 26, 0..14, 27]
    - V2[0]=q23 erased via Theorem 36 HMR (rebuilt in 5 CCX in DIV2_UNDO!)
    - Clean wires exiting DIV2: CLEAN_POST_DIV2 = [22, 23, 28, 29, 30, 31] (6 clean wires!)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Sequence

import kickmix as km
from km_core import (
    AddRecord,
    BitSpec,
    KMCompiler,
    _maj_fwd_and_sum,
    _xor_spec_into,
    add_bits_fwd,
    add_bits_undo,
)
from stage_nrc import Q_F8, Q_F9, Q_S3, Q_V7

# Exact wire orderings for ARCH D36-B18 (r1=18, F1=5; r2=18, F2=1)
V1_QS = [22, 23, 24, 25, 26] + list(range(15))     # 20 wires: pos -5..-1 (q22..26), pos 0..14 (q0..14)
S1_Q = 27                                           # copy of s[1] (becomes MSB of Q1 / D_int / P19!)
SCR_DIV1 = [28, 29, 30]                             # 3 permanent scratch wires during DIV1
DINT_QS = [24, 25, 26] + list(range(15)) + [27]    # 19 wires: D_int[0..18] (bit 0 = q24, bit 18 = q27)
V2_QS = [23] + DINT_QS                              # 20 wires: pos -1 (q23=1), pos 0..18 (D_int[0..18])
SCR_DIV2 = [22, 28, 29, 30, 31]                     # 5 permanent scratch wires during DIV2 (after f8 fold!)
P19_QS = DINT_QS                                    # 19 wires: P19[0..18] (bit 0 = q24, bit 18 = q27)
CLEAN_POST_DIV2 = [22, 23, 28, 29, 30, 31]          # 6 clean wires after DIV2!


def _dbit_spec(i: int) -> BitSpec:
    if i == 0 or i == 8:
        return 1
    if 1 <= i <= 7:
        return ("w", Q_V7[i - 1])
    return 0


def _compute_1and_cin_fwd(comp: KMCompiler, sign_q: int, s_ref_q: int, dm1_q: int, dm2_q: int, cin_q: int) -> None:
    comp.cx(s_ref_q, sign_q)
    comp.x(sign_q)
    comp.cx(dm2_q, dm1_q)
    comp.ccx(sign_q, dm1_q, cin_q)
    comp.cx(dm2_q, dm1_q)
    comp.x(sign_q)
    comp.cx(s_ref_q, sign_q)
    comp.cx(dm1_q, cin_q)


def _erase_1and_cin_hmr(comp: KMCompiler, sign_q: int, s_ref_q: int, dm1_q: int, dm2_q: int, cin_q: int) -> None:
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


def _rebuild_2bit_bottom_div1(
    comp: KMCompiler,
    b0_q: int,
    b1_q: int,
    sign_11: int,
    sign_12: int,
    sign_13: int,
    signs_14_to_18: Sequence[int],
    cin_tmp_q: int,
) -> None:
    """Theorem 39 exact 2-bit bottom-stream rebuild into clean |0> (b0_q, b1_q) in 12 Toffolis, 0 extra debts!
    Replays exact mod-4 updates of rows j = 10..18 (sh = -4..-12) on (V1[0]=pos -5, V1[1]=pos -4):
      - Row 10 (sh=-4, lo=1): adds +-d[0] = +-1 to b1 -> b1 ^= 1 (0 Tof)
      - Row 11 (sh=-5, lo=0): b0=0 before -> b0=1, b1 ^= v7[0] ^ (1 ^ s_11) (0 Tof!)
      - Rows 12..18 (i_lo=1..7): 2-bit mod-4 framed add of [d[i_lo], d[i_lo+1]] + cin_j -> 1 CCX/row (+5 carry ANDs)!
    """
    # Row 10: b1 ^= 1
    comp.x(b1_q)
    # Row 11: b0 = 1, b1 ^= v7[0] ^ 1 ^ sign_11  (note: X(b1) twice cancels -> just CX(v7[0], b1); CX(sign_11, b1)!)
    comp.x(b0_q)
    comp.cx(Q_V7[0], b1_q)
    comp.cx(sign_11, b1_q)
    comp.x(b1_q)  # wait: Row 10 X(b1) + Row 11 X(b1) => net X(b1) twice = identity; keep explicit for clarity!

    # Wait: let's double check Row 10 + Row 11 algebra!
    #   Before Row 10: (b1, b0) = (0, 0).
    #   Row 10 (lo=1, a=1, cin=0): b1 <- (0 +- 1) mod 2 = 1! So (b1, b0) = (1, 0).
    #   Row 11 (lo=0, a0=1, a1=v7[0], cin=0):
    #     If s_11 == 1 (+): (1, 0) + (v7[0], 1) = (1 ^ v7[0], 1) -> b0=1, b1 = 1 ^ v7[0].
    #     If s_11 == 0 (-): ~((1, 0)) = (0, 1); (0, 1) + (v7[0], 1) = (v7[0]^1, 0); ~ -> (v7[0], 1) -> b0=1, b1 = v7[0]!
    #   BOTH cases: b0 = 1, b1 = v7[0] ^ s_11!
    #   CHECK our 4 lines above:
    #     b1 started 0 -> X(b1) [1] -> CX(v7[0], b1) [1^v7[0]] -> CX(sign_11, b1) [1^v7[0]^s_11] -> X(b1) [v7[0]^s_11]!
    #   EXACT!!

    # Rows 12..18 (i_lo = 1..7)
    row_signs = [sign_12, sign_13] + list(signs_14_to_18)
    s_ref = sign_13
    for idx, i_lo in enumerate(range(1, 8)):
        sj = row_signs[idx]
        a0 = _dbit_spec(i_lo)
        a1 = _dbit_spec(i_lo + 1)
        is_1and = False
        if i_lo == 1:
            cin_spec: BitSpec = ("w", sj)
        elif i_lo == 2:
            cin_spec = ("inv", sj)
        else:
            dm1_q = Q_V7[i_lo - 2]
            dm2_q = Q_V7[i_lo - 3]
            _compute_1and_cin_fwd(comp, sj, s_ref, dm1_q, dm2_q, cin_tmp_q)
            cin_spec = ("w", cin_tmp_q)
            is_1and = True

        # Frame (b0, b1) on sj
        comp.x(b0_q); comp.cx(sj, b0_q)
        comp.x(b1_q); comp.cx(sj, b1_q)
        # 2-bit mod-4 add: b1 ^= MAJ(a0, b0, cin) ^ a1; b0 <- a0 ^ b0 ^ cin (EXACTLY 1 CCX!)
        _maj_fwd_and_sum(comp, a0, b0_q, cin_spec, b1_q, update_b=True)
        _xor_spec_into(comp, a1, b1_q)
        # Unframe (b0, b1)
        comp.cx(sj, b1_q); comp.x(b1_q)
        comp.cx(sj, b0_q); comp.x(b0_q)

        if is_1and:
            _erase_1and_cin_hmr(comp, sj, s_ref, dm1_q, dm2_q, cin_tmp_q)


def _rebuild_1bit_bottom_div2(
    comp: KMCompiler,
    bot_q: int,
    sign_11: int,
    sign_12: int,
    signs_13_to_17: Sequence[int],
) -> None:
    """Theorem 36 exact 1-bit pure-XOR bottom-wire rebuild for DIV2 (init_val=1 -> 5 CCX!)."""
    comp.cx(Q_V7[0], bot_q)
    comp.cx(sign_11, bot_q)
    comp.cx(sign_12, bot_q)
    for k in range(5):
        sj = signs_13_to_17[k]
        dm2 = Q_V7[k]
        dm1 = Q_V7[k + 1]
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
    cin_type: str
    s_ref_q: Optional[int] = None
    dm1_q: Optional[int] = None
    dm2_q: Optional[int] = None
    undo_avail_scr: List[int] = None  # type: ignore[assignment]


@dataclass
class Div1B18Record:
    rows: List[DivRowMeta]
    m_b0: km.b
    m_b1: km.b
    sign_11: int
    sign_12: int
    sign_13: int
    signs_14_to_18: List[int]


@dataclass
class Div2B18Record:
    rows: List[DivRowMeta]
    m_bot: km.b
    sign_11: int
    sign_12: int
    signs_13_to_17: List[int]


def emit_div1_b18_fwd(comp: KMCompiler) -> Div1B18Record:
    """DIV1 (delta / d, shift_top=5, rows=18, F1=5, rule='1and') forward -> 128.0 Toffolis!"""
    F1 = 5
    comp.cx(V1_QS[19], S1_Q)
    anc2 = SCR_DIV1[:2]
    cin_q = SCR_DIV1[2]

    row_metas: List[DivRowMeta] = []
    s_ref_q: Optional[int] = None
    sign_11 = sign_12 = sign_13 = -1
    signs_14_18: List[int] = []

    for j in range(1, 19):
        sh = 6 - j
        sign_q = S1_Q if j == 1 else V1_QS[16 - j + F1]

        if sh >= -F1:
            lo = sh + F1
            win = V1_QS[lo : lo + 10]
            addend = [_dbit_spec(i) for i in range(9)]
            avail_scr = V1_QS[: min(lo, F1)] + list(SCR_DIV1)
            if j == 11:
                sign_11 = sign_q
            for w in win:
                comp.x(w); comp.cx(sign_q, w)
            rec = add_bits_fwd(comp, win[:9], addend, 0, anc2, top_target=win[9])
            for w in win:
                comp.cx(sign_q, w); comp.x(w)
            row_metas.append(DivRowMeta(j, sign_q, list(win), rec, "const", undo_avail_scr=avail_scr))
        else:
            i_lo = -F1 - sh  # 1..7 (for j=12..18)
            win = V1_QS[0 : 10 - i_lo]
            addend = [_dbit_spec(i) for i in range(i_lo, 9)]
            avail_scr = list(SCR_DIV1)

            if i_lo == 1:
                sign_12 = sign_q
                cin_spec: BitSpec = ("w", sign_q)
                ctype = "const"
                dm1_q = dm2_q = None
            elif i_lo == 2:
                sign_13 = sign_q
                s_ref_q = sign_q
                cin_spec = ("inv", sign_q)
                ctype = "const"
                dm1_q = dm2_q = None
            else:  # 3 <= i_lo <= 7
                signs_14_18.append(sign_q)
                dm1_q = Q_V7[i_lo - 2]
                dm2_q = Q_V7[i_lo - 3]
                _compute_1and_cin_fwd(comp, sign_q, s_ref_q, dm1_q, dm2_q, cin_q)  # type: ignore[arg-type]
                cin_spec = ("w", cin_q)
                ctype = "1and"

            for w in win:
                comp.x(w); comp.cx(sign_q, w)
            rec = add_bits_fwd(comp, win[:-1], addend, cin_spec, anc2, top_target=win[-1])
            for w in win:
                comp.cx(sign_q, w); comp.x(w)

            if ctype == "1and":
                _erase_1and_cin_hmr(comp, sign_q, s_ref_q, dm1_q, dm2_q, cin_q)  # type: ignore[arg-type]
                avail_scr = [q for q in SCR_DIV1 if q != cin_q]

            row_metas.append(DivRowMeta(j, sign_q, list(win), rec, ctype, s_ref_q, dm1_q, dm2_q, avail_scr))

    # Theorem 39: HMR the 2 bottom |0>-initialized fractional wires V1_QS[0]=q22, V1_QS[1]=q23 (0 Tof!)
    m_b0 = comp.hmr(V1_QS[0])
    m_b1 = comp.hmr(V1_QS[1])
    # Convert Q1 signs to D_int = -(Q1 + 1): flip ONLY MSB s[1] on S1_Q (q27)!
    comp.x(S1_Q)
    return Div1B18Record(
        rows=row_metas, m_b0=m_b0, m_b1=m_b1,
        sign_11=sign_11, sign_12=sign_12, sign_13=sign_13, signs_14_to_18=signs_14_18,
    )


def emit_div1_b18_undo(comp: KMCompiler, d1_rec: Div1B18Record) -> None:
    """Exact inverse of `emit_div1_b18_fwd` (Theorem 39 2-bit rebuild + carry-bank pebbling!)."""
    comp.x(S1_Q)
    # Rebuild (V1[0]=q22, V1[1]=q23) in 12 Toffolis and repay m_b0, m_b1!
    _rebuild_2bit_bottom_div1(
        comp, V1_QS[0], V1_QS[1],
        d1_rec.sign_11, d1_rec.sign_12, d1_rec.sign_13, d1_rec.signs_14_to_18,
        cin_tmp_q=SCR_DIV1[2],
    )
    with comp.cond(d1_rec.m_b0):
        comp.z(V1_QS[0])
    with comp.cond(d1_rec.m_b1):
        comp.z(V1_QS[1])

    cin_q_fwd = SCR_DIV1[2]
    for rm in reversed(d1_rec.rows):
        if rm.cin_type == "1and":
            _compute_1and_cin_fwd(comp, rm.sign_q, rm.s_ref_q, rm.dm1_q, rm.dm2_q, cin_q_fwd)  # type: ignore[arg-type]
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

    comp.cx(V1_QS[19], S1_Q)


def emit_div2_b18_fwd(comp: KMCompiler, scr_pool: Sequence[int] = SCR_DIV2) -> Div2B18Record:
    """DIV2 ((2*D_int+1)/d, rows=18, F2=1, rule='1and') forward -> 121.0 Toffolis!"""
    F2 = 1
    comp.x(V2_QS[0])  # q23 = |1>
    anc2 = list(scr_pool[:2])
    cin_q = scr_pool[2]

    row_metas: List[DivRowMeta] = []
    z_ref_q: Optional[int] = None
    sign_11 = sign_12 = -1
    signs_13_17: List[int] = []

    for j in range(1, 19):
        sh = 9 - j
        sign_q = V2_QS[20 - j]

        if sh >= -F2:
            lo = sh + F2
            win = V2_QS[lo : lo + 10]
            addend = [_dbit_spec(i) for i in range(9)]
            for w in win:
                comp.x(w); comp.cx(sign_q, w)
            rec = add_bits_fwd(comp, win[:9], addend, 0, anc2, top_target=win[9])
            for w in win:
                comp.cx(sign_q, w); comp.x(w)
            row_metas.append(DivRowMeta(j, sign_q, list(win), rec, "const", undo_avail_scr=list(scr_pool)))
        else:
            i_lo = -F2 - sh  # 1..8
            win = V2_QS[0 : 10 - i_lo]
            addend = [_dbit_spec(i) for i in range(i_lo, 9)]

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
            else:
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

            row_metas.append(DivRowMeta(j, sign_q, list(win), rec, ctype, z_ref_q, dm1_q, dm2_q, list(scr_pool)))

    m_bot = comp.hmr(V2_QS[0])
    for q in P19_QS[:-1]:
        comp.x(q)
    return Div2B18Record(rows=row_metas, m_bot=m_bot, sign_11=sign_11, sign_12=sign_12, signs_13_to_17=signs_13_17)


def emit_div2_b18_undo(comp: KMCompiler, d2_rec: Div2B18Record, scr_pool: Sequence[int] = SCR_DIV2) -> None:
    """Exact inverse of `emit_div2_b18_fwd` (Theorem 36 1-bit rebuild + carry-bank pebbling!)."""
    for q in P19_QS[:-1]:
        comp.x(q)
    _rebuild_1bit_bottom_div2(comp, V2_QS[0], d2_rec.sign_11, d2_rec.sign_12, d2_rec.signs_13_to_17)
    with comp.cond(d2_rec.m_bot):
        comp.z(V2_QS[0])

    cin_q_fwd = scr_pool[2]
    for rm in reversed(d2_rec.rows):
        if rm.cin_type == "1and":
            _compute_1and_cin_fwd(comp, rm.sign_q, rm.s_ref_q, rm.dm1_q, rm.dm2_q, cin_q_fwd)  # type: ignore[arg-type]
            scr_u = [q for q in scr_pool if q != cin_q_fwd]
        else:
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

    comp.x(V2_QS[0])


def _self_test() -> None:
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m
    from test_theorem28_arch_b35 import div1_delta_d_trunc
    from fast_b35_d36 import div2_clean
    from stage_nrc import emit_norm_fwd, emit_norm_undo, emit_root_centre_fwd, emit_root_centre_undo

    print("=== stage_div12_b18.py Gate-Level Verification (D36-B18: r1=18 F1=5 + r2=18 F2=1, Q=36) ===", flush=True)
    rng = np.random.default_rng(2027)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), rng.integers(256, MAX_X + 1, size=1793, dtype=np.int64)])
    n_shots = len(xs)
    x_bits = ((xs[None, :] >> np.arange(22, dtype=np.int64)[:, None]) & 1).astype(np.bool_)

    k_exp, n_exp, Q_exp, d_exp, delta_exp = norm_root_m(xs, m=7)
    s1_exp, Q1_exp, _ = div1_delta_d_trunc(Q_exp, delta_exp, rows=18, F1=5, rule="1and")
    z2_exp, P19_exp, _, _ = div2_clean(Q_exp, Q1_exp, np.zeros_like(k_exp), rows1=18, rows2=18, F2=1, fold_k8=False)

    # 1. FWD check (without f8 fold in standalone test: scr_pool = [22, 28, 29, 30])
    cf = KMCompiler(36)
    emit_norm_fwd(cf)
    emit_root_centre_fwd(cf)
    emit_div1_b18_fwd(cf)
    emit_div2_b18_fwd(cf, scr_pool=[22, 28, 29, 30])
    circ_f = cf.finish()

    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=1)
    sim_f.write_across_shots(cf.x_reg, x_bits)
    sim_f.do(circ_f)
    out_f = np.asarray(sim_f.read_across_shots(cf.qs), dtype=np.int64)
    P19_got = sum(out_f[P19_QS[i]] << i for i in range(19))
    P19_got = np.where(P19_got >= (1 << 18), P19_got - (1 << 19), P19_got)
    dirty_f = int(np.sum([out_f[q] for q in [22, 23, 28, 29, 30]]))
    assert np.array_equal(P19_got, P19_exp), f"P19 mismatch! first bad: {np.where(P19_got != P19_exp)[0][:5]}"
    assert dirty_f == 0, f"FWD dirty={dirty_f}"
    tof_f = sim_f.operation_statistics().num_toffoli_like / n_shots
    print(f"  PASS FWD (2,048 shots!): Q={circ_f.num_qubits}, total_fwd_Tof={tof_f:.2f} (121 NRC + 128 DIV1 + 121 DIV2 = 370.00), 0 err, 0 dirty!")

    # 2. RT check across 3 seeds (verifying Theorem 39 2-bit rebuild + Theorem 36 1-bit rebuild!)
    crt = KMCompiler(36)
    emit_norm_fwd(crt)
    rc_rec = emit_root_centre_fwd(crt)
    d1_rec = emit_div1_b18_fwd(crt)
    d2_rec = emit_div2_b18_fwd(crt, scr_pool=[22, 28, 29, 30])
    emit_div2_b18_undo(crt, d2_rec, scr_pool=[22, 28, 29, 30])
    emit_div1_b18_undo(crt, d1_rec)
    emit_root_centre_undo(crt, rc_rec)
    emit_norm_undo(crt)
    circ_rt = crt.finish()

    tof_rts = []
    for sd in (5, 37, 101):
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
