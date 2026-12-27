"""stage_nrc.py — Clean-from-Source Apache-2.0 NORM + ROOT + CENTRE (FWD & UNDO) for ARCH D-36 (Q <= 36).

Global wire map (36 qubits q0..q35):
  Input : x[0..21] on q0..q21, q22..q35 strictly |0>.
  Output:
    - delta[0..14] (15-bit signed n - (8Q+4)^2) on q0..q14
    - v7[0..6]     (Q[0..6], d = 257 + 2*v7)    on q15..q21
    - f8           (Gray-code [k in {8, 9}])    on q31
    - f9           (Gray-code [k in {9, 10}])   on q32
    - s3           ([k0_s3, k1_s3, k2_s3])      on q33, q34, q35  (k for k<=7, 7 for k>=8)
    - q22..q30 strictly |0> (9 clean ancillas -> carry-bank 0-premium undo for ROOT & CENTRE!)

Toffoli counts (exact):
  - ROOT   : 35.0 fwd / 35.0 undo (exact floor, 0 undo premium!)
  - CENTRE :  9.0 fwd /  9.0 undo (exact floor, 0 undo premium!)
  - NORM   : 77.0 fwd / 78.0 undo (clean Gray-code k=0..10 with 0-Toffoli HMR+CZ thermometer erasure;
             0 special cases for x=1,2,3!).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Sequence, Tuple

import kickmix as km
from km_core import AddRecord, BitSpec, KMCompiler, add_bits_fwd, add_bits_undo


# Global wire indices for ARCH D-36
Q_X = list(range(22))
Q_DELTA = list(range(15))
Q_V7 = list(range(15, 22))
Q_CLEAN_NRC = list(range(22, 31))  # 9 clean wires after NORM
Q_F8 = 31
Q_F9 = 32
Q_S3 = [33, 34, 35]  # [k0_s3, k1_s3, k2_s3]


def _and_into_zero_fwd(comp: KMCompiler, a: int, b: int, dst: int, inv_a: bool = False, inv_b: bool = False) -> None:
    if inv_a: comp.x(a)
    if inv_b: comp.x(b)
    comp.ccx(a, b, dst)
    if inv_b: comp.x(b)
    if inv_a: comp.x(a)


def _and_erase_hmr(comp: KMCompiler, a: int, b: int, dst: int, inv_a: bool = False, inv_b: bool = False) -> None:
    """Erase dst = (~)a & (~)b to |0> with 0 Toffolis via HMR + conditional CZ!"""
    m = comp.hmr(dst)
    with comp.cond(m):
        if inv_a: comp.x(a)
        if inv_b: comp.x(b)
        comp.cz(a, b)
        if inv_b: comp.x(b)
        if inv_a: comp.x(a)


def _cswap_shift_left(comp: KMCompiler, ctrl: int, qs: Sequence[int], shift: int) -> None:
    """In-place controlled left shift by `shift` bits (top-down CSWAPs, 1 Tof/bit).
    Valid whenever qs[L-shift .. L-1] == 0 when ctrl == 1!
    """
    L = len(qs)
    for i in range(L - shift - 1, -1, -1):
        comp.cswap(ctrl, qs[i], qs[i + shift])


def _cswap_shift_right(comp: KMCompiler, ctrl: int, qs: Sequence[int], shift: int) -> None:
    """Exact inverse of `_cswap_shift_left` (bottom-up CSWAPs)."""
    L = len(qs)
    for i in range(0, L - shift):
        comp.cswap(ctrl, qs[i], qs[i + shift])


def _butterfly_lanes_network(L: int, K: int) -> List[Tuple[int, int, List[int]]]:
    """Pruned low-bit-first zero-supported binary butterfly shift network for a lane of L positions
    shifted up by k in 0..K when top k positions are zero (mechanism credit: Syed Asad Ali / FC2 Apache-2.0).
    Returns list of (a, b, terms) where selector(k) = XOR_{j in terms} P[j] (j=0 means const 1).
      L=11, K=10 -> 17 CSWAPs; L=10, K=10 -> 15 CSWAPs!
    """
    nst = max(1, K.bit_length())
    raw = []
    for j in range(nst):
        d = 1 << j
        for p in range(L):
            q = p + d
            if (p & d) or q >= L:
                continue
            truth = sum(((((k >> j) & 1) ^ int((p % d) < (k % d))) << k) for k in range(K + 1))
            raw.append([p, q, truth, False])
    for k in range(K + 1):
        st = list(range(L - k)) + [None] * k
        for op in raw:
            if (op[2] >> k) & 1:
                a, b = op[0], op[1]
                if st[a] is not None or st[b] is not None:
                    op[3] = True
                st[a], st[b] = st[b], st[a]
    out: List[Tuple[int, int, List[int]]] = []
    for a, b, truth, live in raw:
        if not live:
            continue
        terms = [j for j in range(K + 1) if ((truth >> j) & 1) ^ (((truth >> (j - 1)) & 1) if j else 0)]
        out.append((a, b, terms))
    return out


_NORM_NET11 = _butterfly_lanes_network(11, 10)  # 17 CSWAPs!
_NORM_NET10 = _butterfly_lanes_network(10, 10)  # 15 CSWAPs!


def emit_norm_fwd(comp: KMCompiler) -> None:
    """V2 Ultra-Compact NORM forward (51.0 Tof vs 77.0 in V1 -> -26.0 Tof!):
      - `p1free`: x[21] & x[20] == 0 for all x <= 3,133,452 < 3*2^20 -> P[1] = 1 ^ x[21] ^ x[20] (0 Tof!)
      - `odd10`: thermometer chain moves leading odd bit onto Lodd (q32) and clears X[21], shrinking odd lane to 15 CSWAPs!
      - Pruned butterfly lanes: 17 even + 15 odd = 32 CSWAPs (vs 58 in V1!)
      - Zero-Toffoli flag extraction onto (s3=[33,34,35], f8=31, f9=32) + HMR+CZ erasure of q22..q30!
    """
    t = [None] + list(range(22, 32))  # P[1..10] on q22..q31
    lodd = 32
    tmp = 33  # clean during thermometer & butterfly shift (used as selector `s`!)
    k0, k1, k2 = Q_S3

    # 1. Invert X[2..21] so zero-checks are positive ANDs
    for w in range(2, 22):
        comp.x(w)

    # p1free: P[1] = ~x[21] & ~x[20] = 1 ^ (~x[21]) ^ (~x[20]) (0 Toffolis!)
    comp.cx(21, t[1]); comp.cx(20, t[1]); comp.x(t[1])

    # odd10 thermometer chain (19 Toffolis total: 18 for j=2..10 + 1 for X[1])
    comp.x(lodd); comp.cx(21, lodd); comp.cx(lodd, 21)
    for j in range(2, 11):
        a, b = 23 - 2 * j, 22 - 2 * j
        comp.ccx(t[j - 1], a, tmp)      # tmp = P[j-1] & ~x_a
        comp.ccx(tmp, b, t[j])          # P[j] = tmp & ~x_b
        comp.cx(t[j - 1], lodd); comp.cx(tmp, lodd)
        comp.cx(t[j - 1], a); comp.cx(tmp, a)
        comp.cx(t[j], tmp); comp.cx(t[j], t[j - 1])
        comp.x(lodd)
        _and_erase_hmr(comp, t[j - 1], lodd, tmp)
        comp.x(lodd)
        comp.cx(t[j], t[j - 1])
    # Final odd bit X[1] when k == 10 (P[10] == 1):
    comp.x(1); comp.ccx(t[10], 1, tmp); comp.x(1)
    comp.cx(t[10], lodd); comp.cx(tmp, lodd)
    comp.cx(t[10], 1); comp.cx(tmp, 1)
    comp.x(lodd)
    _and_erase_hmr(comp, t[10], lodd, tmp)
    comp.x(lodd)

    for w in range(2, 22):
        comp.x(w)

    # 2. Pruned low-bit-first butterfly shift: 17 even CSWAPs + 15 odd CSWAPs = 32 CSWAPs!
    def _sel(terms: Sequence[int]) -> None:
        for j in terms:
            if j == 0:
                comp.x(tmp)
            else:
                comp.cx(t[j], tmp)

    for a, b, terms in _NORM_NET11:
        _sel(terms); comp.cswap(tmp, 2 * a, 2 * b); _sel(terms)
    for a, b, terms in _NORM_NET10:
        _sel(terms); comp.cswap(tmp, 2 * a + 1, 2 * b + 1); _sel(terms)

    # Move Lodd back onto X[21] (currently |0>) -> frees q32 (lodd = |0>)!
    comp.cx(lodd, 21); comp.cx(21, lodd)

    # 3. Extract s3 = (k0_s3, k1_s3, k2_s3) and f9 onto q33, q34, q35, q32 (0 Toffolis!)
    for m in range(1, 8):
        comp.cx(t[m], k0)
    for m in (2, 4, 6):
        comp.cx(t[m], k1)
    comp.cx(t[4], k2)
    comp.cx(t[9], Q_F9)

    # 4. Overwrite t[10] (q31) -> f8 = t[8] ^ t[10], then erase ALL t[1..9] (q22..q30) for 0 TOFFOLIS!!
    comp.cx(t[8], Q_F8)
    comp.cx(Q_F9, t[9])
    comp.cx(Q_F8, t[8])
    _and_erase_hmr(comp, Q_F9, Q_F8, t[8], inv_a=False, inv_b=True)
    comp.cx(k2, t[4])
    comp.cx(k2, t[3]); comp.cx(t[7], t[3])
    comp.cx(t[6], t[5]); comp.cx(t[7], t[5])
    comp.cx(t[2], t[1]); comp.cx(k0, t[1]); comp.cx(t[5], t[1]); comp.cx(t[3], t[1]); comp.cx(t[7], t[1])
    comp.cx(k2, t[2]); comp.cx(k1, t[2]); comp.cx(t[6], t[2])
    _and_erase_hmr(comp, k2, k0, t[5])
    _and_erase_hmr(comp, k1, k0, t[3])
    _and_erase_hmr(comp, t[6], k0, t[7])
    _and_erase_hmr(comp, k2, k1, t[6])


def emit_norm_undo(comp: KMCompiler) -> None:
    """V2 Ultra-Compact NORM undo (43.5 Tof vs 67.5 in V1 -> -24.0 Tof! Total NORM_RT = 94.5 vs 144.5 = -50.0 Tof!):
      - Rebuilds t[1..10] from (s3, f8, f9) in 5 Tof,
      - Un-shifts BOTH lanes via reversed 17-CSWAP butterfly (34 CSWAPs vs 58!),
      - Erases t[10..2] via 0.5x conditional HMR+CZ (4.5 Tof) + p1free t[1] (0 Tof)!
    """
    k0, k1, k2 = Q_S3
    t = [None] + list(range(22, 32))  # t[1]=q22 .. t[10]=q31
    tmp = 32  # clean |0> once t[9] is copied off Q_F9!

    # 1. Exact 5-Toffoli rebuild of ALL t[1..10] on q22..q31
    _and_into_zero_fwd(comp, k2, k1, t[6])
    _and_into_zero_fwd(comp, t[6], k0, t[7])
    _and_into_zero_fwd(comp, k1, k0, t[3])
    _and_into_zero_fwd(comp, k2, k0, t[5])
    comp.cx(k2, t[2]); comp.cx(k1, t[2]); comp.cx(t[6], t[2])
    comp.cx(t[2], t[1]); comp.cx(k0, t[1]); comp.cx(t[5], t[1]); comp.cx(t[3], t[1]); comp.cx(t[7], t[1])
    comp.cx(t[7], t[5]); comp.cx(t[6], t[5])
    comp.cx(t[7], t[3]); comp.cx(k2, t[3])
    comp.cx(k2, t[4])
    _and_into_zero_fwd(comp, Q_F9, Q_F8, t[8], inv_a=False, inv_b=True)
    comp.cx(Q_F8, t[8])
    comp.cx(Q_F9, t[9])
    comp.cx(t[8], Q_F8)  # q31 = t[10]!

    # 2. Erase s3 = (k0, k1, k2) and Q_F9 = t[9] RIGHT NOW (0 Tof -> frees tmp = q32 for butterfly selector!)
    comp.cx(t[9], Q_F9)
    comp.cx(t[4], k2)
    for m in (2, 4, 6): comp.cx(t[m], k1)
    for m in range(1, 8): comp.cx(t[m], k0)

    # 3. Exact reversed 17-CSWAP butterfly on BOTH even and odd lanes (34 CSWAPs!)
    def _sel(terms: Sequence[int]) -> None:
        for j in terms:
            if j == 0:
                comp.x(tmp)
            else:
                comp.cx(t[j], tmp)

    for a, b, terms in reversed(_NORM_NET11):
        _sel(terms)
        comp.cswap(tmp, 2 * a + 1, 2 * b + 1)
        comp.cswap(tmp, 2 * a, 2 * b)
        _sel(terms)

    # 4. Erase t[10] down to t[2] against restored x[0..21] via conditional HMR+CZ (4.5 expected Tof!)
    for m in range(10, 1, -1):
        hi = 23 - 2 * m
        lo = 22 - 2 * m
        mt = comp.hmr(t[m])
        with comp.cond(mt):
            _and_into_zero_fwd(comp, t[m - 1], hi, tmp, inv_a=False, inv_b=True)
            comp.x(lo); comp.cz(tmp, lo); comp.x(lo)
            _and_erase_hmr(comp, t[m - 1], hi, tmp, inv_a=False, inv_b=True)
    # p1free erase of t[1] = 1 ^ x[21] ^ x[20] (0 Toffolis!)
    comp.x(t[1]); comp.cx(20, t[1]); comp.cx(21, t[1])


@dataclass
class RootCentreRecord:
    root_recs: List[AddRecord]
    centre_rec: AddRecord


def emit_root_centre_fwd(comp: KMCompiler, anc_pool: Sequence[int] = Q_CLEAN_NRC) -> RootCentreRecord:
    """Exact 7-row non-restoring ROOT (35 Tof) + 1-row CENTRE (9 Tof) on q0..q21.
    Input : n[0..21] on q0..q21 (in [2^20, 2^22)).
    Output: delta[0..14] on q0..q14 (15-bit signed), v7[0..6] = Q[0..6] on q15..q21.
    Uses anc_pool[:2] forward; leaves all anc_pool clean |0>.
    """
    anc2 = list(anc_pool[:2])
    root_recs: List[AddRecord] = []

    # Pre-step: n[20..21] -= 1 (0 Toffolis!)
    comp.cx(20, 21)
    comp.x(21)
    comp.x(20)

    # Row 1 (j=6): win = q[18..21], subtract 5 = add 11 (0b1011) mod 16 -> 2 Tof!
    r1 = add_bits_fwd(comp, [18, 19, 20, 21], [1, 1, 0, 1], 0, anc2, top_target=None)
    root_recs.append(r1)
    comp.x(21)  # q21 now holds Q[6] = 1 - s_1

    # Rows r = 2..7 (j = 5..0): 3, 4, 5, 6, 7, 8 Tof (sum = 35 Tof!)
    for r in range(2, 8):
        lo = 20 - 2 * r
        hi = 22 - r
        win = list(range(lo, hi + 1))  # length r + 3
        ctrl = 23 - r                  # Q[7 - (r - 1)] = 1 - s_{r-1}
        for w in win:
            comp.cx(ctrl, w)
        addend: List[BitSpec] = (
            [1, ("inv", ctrl), ("w", ctrl)]
            + [("w", q) for q in range(24 - r, 22)]
            + [1, 0]
        )
        assert len(addend) == len(win)
        rec = add_bits_fwd(comp, win, addend, 0, anc2, top_target=None)
        root_recs.append(rec)
        for w in win:
            comp.cx(ctrl, w)
        comp.x(hi)  # q[hi] now holds Q[7 - r] = 1 - s_r

    # CENTRE: win = q[4..14] (11 bits), ctrl = q15 (Q[0] = 1 - s_7) -> 9 Tof!
    win_c = list(range(4, 15))
    ctrl_c = 15
    for w in win_c:
        comp.cx(ctrl_c, w)
    addend_c: List[BitSpec] = [1, ("inv", ctrl_c)] + [("w", q) for q in range(15, 22)] + [1, 0]
    assert len(addend_c) == len(win_c)
    centre_rec = add_bits_fwd(comp, win_c, addend_c, 0, anc2, top_target=None)
    for w in win_c:
        comp.cx(ctrl_c, w)

    return RootCentreRecord(root_recs=root_recs, centre_rec=centre_rec)


def emit_root_centre_undo(comp: KMCompiler, rc_rec: RootCentreRecord, anc_pool: Sequence[int] = Q_CLEAN_NRC) -> None:
    """Exact inverse of `emit_root_centre_fwd` using full 9-wire carry bank -> 9 + 35 = 44.0 Tof (0 undo premium!)."""
    # Undo CENTRE (9 carries on 9 scratch wires -> exact 9.0 Tof!)
    win_c = list(range(4, 15))
    ctrl_c = 15
    for w in win_c:
        comp.cx(ctrl_c, w)
    add_bits_undo(comp, rc_rec.centre_rec, anc_pool)
    for w in win_c:
        comp.cx(ctrl_c, w)

    # Undo ROOT rows 7..2 (8..3 carries on 9 scratch wires -> exact 33.0 Tof!)
    for r in range(7, 1, -1):
        lo = 20 - 2 * r
        hi = 22 - r
        win = list(range(lo, hi + 1))
        ctrl = 23 - r
        comp.x(hi)
        for w in win:
            comp.cx(ctrl, w)
        add_bits_undo(comp, rc_rec.root_recs[r - 1], anc_pool)
        for w in win:
            comp.cx(ctrl, w)

    # Undo ROOT row 1 (2 carries -> exact 2.0 Tof!)
    comp.x(21)
    add_bits_undo(comp, rc_rec.root_recs[0], anc_pool)

    # Undo pre-step (0 Tof!)
    comp.x(20)
    comp.x(21)
    comp.cx(20, 21)


def _self_test() -> None:
    import numpy as np
    from compare_q35_champions import MAX_X, norm_root_m

    print("=== stage_nrc.py Gate-Level Verification (NORM + ROOT + CENTRE FWD & UNDO) ===", flush=True)
    rng = np.random.default_rng(2026)
    xs_rand = rng.integers(256, MAX_X + 1, size=1793, dtype=np.int64)
    xs = np.concatenate([np.arange(1, 256, dtype=np.int64), xs_rand])  # 2,048 shots covering ALL x=1..255 + random!
    n_shots = len(xs)
    x_bits = ((xs[None, :] >> np.arange(22, dtype=np.int64)[:, None]) & 1).astype(np.bool_)

    k_exp, n_exp, Q_exp, d_exp, delta_exp = norm_root_m(xs, m=7)
    s3_exp = np.minimum(k_exp, 7)
    f8_exp = ((k_exp == 8) | (k_exp == 9)).astype(np.int64)
    f9_exp = ((k_exp == 9) | (k_exp == 10)).astype(np.int64)

    # 1. Test NORM_FWD + ROOT_CENTRE_FWD
    cf = KMCompiler(36)
    emit_norm_fwd(cf)
    emit_root_centre_fwd(cf)
    circ_f = cf.finish()

    sim_f = km.Simulator(batch_size=n_shots, counting_operations=True, seed=1)
    sim_f.write_across_shots(cf.x_reg, x_bits)
    sim_f.do(circ_f)
    out_f = np.asarray(sim_f.read_across_shots(cf.qs), dtype=np.int64)

    delta_got = sum(out_f[i] << i for i in range(15))
    delta_got = np.where(delta_got >= (1 << 14), delta_got - (1 << 15), delta_got)
    v7_got = sum(out_f[15 + i] << i for i in range(7))
    s3_got = out_f[33] + 2 * out_f[34] + 4 * out_f[35]
    f8_got = out_f[Q_F8]
    f9_got = out_f[Q_F9]
    dirty_f = int(np.sum([out_f[q] for q in Q_CLEAN_NRC]))

    assert np.array_equal(delta_got, delta_exp), f"delta mismatch! first bad: {np.where(delta_got != delta_exp)[0][:5]}"
    assert np.array_equal(v7_got, Q_exp - 128), "v7 mismatch!"
    assert np.array_equal(s3_got, s3_exp), "s3 mismatch!"
    assert np.array_equal(f8_got, f8_exp), "f8 mismatch!"
    assert np.array_equal(f9_got, f9_exp), "f9 mismatch!"
    assert dirty_f == 0, f"FWD dirty clean wires: {dirty_f}"
    tof_f = sim_f.operation_statistics().num_toffoli_like / n_shots
    print(f"  PASS FWD (2,048 shots incl ALL x=1..255!): Q={circ_f.num_qubits}, fwd_Tof={tof_f:.2f} (77 NORM + 35 ROOT + 9 CENTRE = 121.00), 0 err, 0 dirty!")

    # 2. Test FULL ROUNDTRIP across 3 seeds (exact restoration, 0 dirty ancillas, 0 phase drift!)
    crt = KMCompiler(36)
    emit_norm_fwd(crt)
    rc_rec = emit_root_centre_fwd(crt)
    emit_root_centre_undo(crt, rc_rec)
    emit_norm_undo(crt)
    circ_rt = crt.finish()

    tof_rts = []
    for sd in (7, 31, 97):
        sim_rt = km.Simulator(batch_size=n_shots, counting_operations=True, seed=sd)
        sim_rt.write_across_shots(crt.x_reg, x_bits)
        sim_rt.do(circ_rt)
        out_rt = np.asarray(sim_rt.read_across_shots(crt.qs), dtype=np.int64)
        x_got = sum(out_rt[i] << i for i in range(22))
        dirty_rt = int(np.sum([out_rt[q] for q in range(22, 36)]))
        ph_bad = sum(1 for i in range(n_shots) if abs(sim_rt.read_shot_phase(i)) > 1e-12)
        assert np.array_equal(x_got, xs), f"RT x mismatch (seed={sd})!"
        assert dirty_rt == 0, f"RT dirty ancillas={dirty_rt} (seed={sd})!"
        assert ph_bad == 0, f"RT phase drift on {ph_bad}/{n_shots} shots (seed={sd})!"
        tof_rts.append(sim_rt.operation_statistics().num_toffoli_like / n_shots)
    tof_u = float(np.mean(tof_rts)) - tof_f
    print(f"  PASS RT (3 x 2,048 shots!): Q={circ_rt.num_qubits}, undo_Tof={tof_u:.2f} (exp ~122.5 = 44.0 RC + 78.5 NORM), 0 x err, 0 dirty, 0 phase err!")


if __name__ == "__main__":
    _self_test()
