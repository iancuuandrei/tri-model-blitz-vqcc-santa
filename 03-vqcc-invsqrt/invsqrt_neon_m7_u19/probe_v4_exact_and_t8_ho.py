"""probe_v4_exact_and_t8_ho.py —
  1. Build V4 with `with comp.region(...)` markers -> exact `vqk profile` Toffoli breakdown of ALL 18 stages!
  2. Test the `T = N0[8..19]` Parity-Slot HO (`U = 2P + ((C_even(T)) | T[0])`) on:
       (a) Cont-root (`1.0*P^2`),
       (b) `DIV1 = delta/d (F1=5, F2=1)` (`1.5*P^2`),
       (c) `DIV1 = delta/d (F1=4, F2=1)` (`1.5*P^2`):
     verify `coll == 0`, `wr == 0`, exact `c_0 = U[8] ^ U[0]` + tiny lift table for `c >> 1`,
     AND exact 3.13M HiGHS LP (with Astra free constant offset!) for 32r & 33r!
"""
from __future__ import annotations

import gc
import json
import os
import sys
import numpy as np

# Part 1 runs in WSL (kickmix), Part 2 runs in Windows/WSL (numpy + highspy)
MODE = sys.argv[1] if len(sys.argv) > 1 else "both"


def run_profile_v4():
    import kickmix as km
    from km_core import KMCompiler
    from stage_bm import N20_QS, emit_end_y35_fwd, emit_end_y35_undo, emit_main_fwd, emit_main_undo
    from stage_div12_c18 import D2_IN_QS, SCR_DIV2, emit_div1_c18_fwd, emit_div1_c18_undo, emit_div2_c18_fwd, emit_div2_c18_undo
    from stage_end import _apply_gated_clf_xor, _get_k_classifiers
    from stage_end_v5 import emit_end_phase_v5
    from stage_ho_c18 import emit_ho_c18_fwd, emit_ho_c18_undo
    from stage_nrc import Q_F8, Q_F9, Q_V7, emit_norm_fwd, emit_norm_undo, emit_root_centre_fwd, emit_root_centre_undo
    from build_d36_c18 import _resolve_clf_wires

    base_dir = os.path.dirname(os.path.abspath(__file__))
    with open(os.path.join(base_dir, "angles_d36_c18_h4_off0_32r.json")) as fp:
        angles_u128 = [int(s) for s in json.load(fp)["angles_u128"]]

    comp = KMCompiler(36, x_len=22)
    k_clfs = _get_k_classifiers()
    net_f9_ho, n_f9_ho = k_clfs["f9_ho"]
    in_f9_ho = _resolve_clf_wires(n_f9_ho)
    net_f8_d2, n_f8_d2 = k_clfs["f8_div2"]
    in_f8_d2 = _resolve_clf_wires(n_f8_d2)

    with comp.region("NORM_FWD"): emit_norm_fwd(comp)
    with comp.region("RC_FWD"): rc_rec = emit_root_centre_fwd(comp)
    with comp.region("DIV1_FWD"): d1_rec = emit_div1_c18_fwd(comp)
    comp.cx(Q_F8, D2_IN_QS[0]); m_f8 = comp.hmr(Q_F8)
    with comp.region("DIV2_FWD"): d2_rec = emit_div2_c18_fwd(comp, scr_pool=SCR_DIV2)
    with comp.region("HO_FWD"): ho_rec = emit_ho_c18_fwd(comp)
    comp.cx(Q_F9, N20_QS[0]); m_f9 = comp.hmr(Q_F9)
    with comp.region("MAIN_FWD"): m_rec = emit_main_fwd(comp)
    with comp.region("Y35_FWD"): emit_end_y35_fwd(comp)
    with comp.region("END"): emit_end_phase_v5(comp, angles_u128)
    with comp.region("Y35_UNDO"): emit_end_y35_undo(comp)
    with comp.region("MAIN_UNDO"): emit_main_undo(comp, m_rec)
    with comp.region("F9_REBUILD"):
        _apply_gated_clf_xor(comp, net_f9_ho, in_f9_ho, Q_F9, [23, 28, 29, 30, 31], list(Q_V7) + list(N20_QS), dst_is_zero=True)
        with comp.cond(m_f9): comp.z(Q_F9)
        comp.cx(Q_F9, N20_QS[0])
    with comp.region("HO_UNDO"): emit_ho_c18_undo(comp, ho_rec)
    with comp.region("DIV2_UNDO"): emit_div2_c18_undo(comp, d2_rec, scr_pool=SCR_DIV2)
    with comp.region("F8_REBUILD"):
        _apply_gated_clf_xor(comp, net_f8_d2, in_f8_d2, Q_F8, [22, 23, 27, 28, 29, 30], list(Q_V7) + list(D2_IN_QS), dst_is_zero=True)
        with comp.cond(m_f8): comp.z(Q_F8)
        comp.cx(Q_F8, D2_IN_QS[0])
    with comp.region("DIV1_UNDO"): emit_div1_c18_undo(comp, d1_rec)
    with comp.region("RC_UNDO"): emit_root_centre_undo(comp, rc_rec)
    with comp.region("NORM_UNDO"): emit_norm_undo(comp)

    circ = comp.finish()
    out_kmb = os.path.join(base_dir, "_v4_profile.kmb")
    with open(out_kmb, "wb") as fp:
        circ.to_file(fp, format="kmb")
    print(f"Wrote {out_kmb}", flush=True)


def run_t8_parity_ho_sweep():
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
    import imodel
    from compare_q35_champions import MAX_X, norm_root_m
    from test_deltad_v2 import div1_delta_over_d_s5
    from test_deltad_19b import div2_19b_s8
    from test_deltad_3m_lp import solve_lp_exact

    def signed_z_T12(P: np.ndarray):
        # T = floor(2P / 256) = P >> 7, only depends on top 12 bits z_1..z_12!
        Pu = P & ((1 << 19) - 1)
        z = [None, ((Pu >> 18) & 1).astype(np.int64)]
        for j in range(2, 13):
            z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
        return z

    def eval_t8_cr(P: np.ndarray, S_cut: int = 13, cube_bits: int = 4, off: int = -5):
        """Pure T12 (z_1..z_12) HO for cont-root: C'(T) = (C & ~1) | T[0]!"""
        z = signed_z_T12(P)
        N0 = (2 * P) & ((1 << 20) - 1)
        T0 = (N0 >> 8) & 1
        acc2 = np.zeros_like(P, dtype=np.int64)
        sum_w2 = 0
        for i in range(1, 13):
            for j in range(i + 1, 13):
                if i + j <= S_cut:
                    w2 = 1 << (14 - i - j)
                    acc2 += (1 - (z[i] ^ z[j])) * w2
                    sum_w2 += w2
        sh = 19 - cube_bits
        Hc = P >> sh
        Bc = (Hc << sh) + (1 << (sh - 1))
        cube_v = np.floor((Bc.astype(np.float64) ** 3) / (2.0 ** 51) + 0.5).astype(np.int64)
        C = ((4096 - sum_w2 + acc2 + 1) >> 1) + cube_v + off
        Cp = (C & ~1) | T0
        return Cp

    def eval_t8_deltad(P: np.ndarray, S_main: int = 13, S_half: int = 13, cube_bits: int = 5, off: int = 0):
        """Pure T12 (z_1..z_12) HO for DIV1=delta/d (1.5*P^2 + 2.5*P^3 + 4.375*P^4): C'(T) = (C & ~1) | T[0]!"""
        z = signed_z_T12(P)
        N0 = (2 * P) & ((1 << 20) - 1)
        T0 = (N0 >> 8) & 1
        # Accumulate in units of 2^-1 (= 0.5) so S_main, S_half <= 14 are exact!
        acc2 = np.zeros_like(P, dtype=np.int64)
        for i in range(1, 13):
            for j in range(i + 1, 13):
                pij = 1 - (z[i] ^ z[j])
                if i + j <= S_main:
                    acc2 += pij << (14 - i - j)  # weight 2^(13-i-j)
                if i + j <= S_half:
                    acc2 += pij << (13 - i - j)  # weight 2^(12-i-j)
        sh = 19 - cube_bits
        Hc = P >> sh
        Bc = (Hc << sh) + (1 << (sh - 1))
        tc = -Bc.astype(np.float64) / (1 << 25)
        c34_2 = np.floor((1 << 28) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)
        C_raw = (acc2 + c34_2 + 1) >> 1
        t = -P.astype(np.float64) / (1 << 25)
        C_id = (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
        mb = int(round(float(np.mean(C_id - C_raw))))
        C = C_raw + mb + off
        Cp = (C & ~1) | T0
        return Cp, C_id

    def check_lift(P_uniq: np.ndarray, Cp: np.ndarray, label: str):
        N0 = (2 * P_uniq) & ((1 << 20) - 1)
        T = (N0 >> 8) & 4095
        L = N0 & 255
        U = (N0 + Cp) & ((1 << 20) - 1)
        raw = 2 * P_uniq + Cp
        wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
        coll = len(P_uniq) - len(np.unique(raw))
        c_true = (L + Cp) >> 8
        c0_rec = ((U >> 8) ^ U) & 1
        c0_mis = int(np.count_nonzero(c0_rec != (c_true & 1)))
        # Check how few top bits of U determine c_hi = c_true >> 1 given (U[19..19-kb+1], U[7], c0)!
        U7 = (U >> 7) & 1
        s_u = (U >> 19) & 1
        H_fold = ((U >> 12) & 127) ^ (s_u * 127)  # 7 folded bits [0..127]
        # Check ambiguity of c_true given (H_fold >> (7-k), s_u, U7, c0):
        best_k = None
        for k_top in (3, 4, 5, 6, 7):
            # Test WITHOUT s_u first, then WITH s_u:
            for use_s in (False, True):
                ht = H_fold >> (7 - k_top)
                key = (ht << 3) | ((s_u if use_s else 0) << 2) | (U7 << 1) | c0_rec
                order = np.argsort(key)
                ks, cs = key[order], c_true[order]
                amb = int(np.sum((ks[1:] == ks[:-1]) & (cs[1:] != cs[:-1])))
                if amb == 0 and best_k is None:
                    best_k = f"H_fold[{k_top}b]+s={int(use_s)}+U7+c0 ({k_top + int(use_s) + 2}in)"
        print(
            f"  [{label}] C'=[{Cp.min()},{Cp.max()}] c=[{c_true.min()},{c_true.max()}] "
            f"wr={wr} coll={coll} c0_mis={c0_mis} lift={best_k}",
            flush=True,
        )
        return wr, coll

    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)

    # (a) Cont-root!
    print("=== (a) CONT-ROOT T12 PARITY-SLOT HO ===", flush=True)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, D_div2, z2; gc.collect()
    uP = np.unique(P19)
    for Sc, cb, off in [(14, 5, -4), (14, 5, -2)]:
        Cpu = eval_t8_cr(uP, Sc, cb, off)
        wr, coll = check_lift(uP, Cpu, f"CR S={Sc} H{cb} off={off}")
        if wr == 0 and coll == 0:
            Cp = eval_t8_cr(P19, Sc, cb, off)
            N20 = imodel._wrap((2 * P19 + Cp) ^ f9, 20)
            y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
            W = imodel.end_word(k, y_m, digits=26, junk=True)
            del Cp, N20, y_m; gc.collect()
            sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
            sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
            del W; gc.collect()
            print(f"      -> 3.13M LP: 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})", flush=True)
    del P19, uP; gc.collect()

    # (b) & (c) DIV1 = delta/d (F1=5, F2=1 & F1=4, F2=1)!
    for F1, F2 in [(5, 1), (4, 1)]:
        print(f"\n=== DIV1=delta/d (F1={F1}, F2={F2}) T12 PARITY-SLOT HO ===", flush=True)
        s1, _ = div1_delta_over_d_s5(Q, delta, F1=F1, rows=18)
        D19 = (1 - s1[1]) << 18
        for j in range(2, 19): D19 = D19 + (s1[j] << (19 - j))
        D19 = imodel._wrap(D19 + (s1[19] ^ f8), 19)
        del s1; gc.collect()
        z2, _ = div2_19b_s8(Q, D19, F2=F2, rows=18)
        _, P19 = imodel.quotient(z2)
        del D19, z2; gc.collect()
        uP = np.unique(P19)
        for Sm, Sh, cb, off in [(13, 13, 4, 0), (13, 13, 5, 0), (14, 13, 5, 0), (14, 14, 5, 0), (14, 14, 5, -1)]:
            Cpu, Cidu = eval_t8_deltad(uP, Sm, Sh, cb, off)
            wr, coll = check_lift(uP, Cpu, f"DD F1={F1} S=({Sm},{Sh}) H{cb} off={off}")
            if wr == 0 and coll == 0:
                Cp, _ = eval_t8_deltad(P19, Sm, Sh, cb, off)
                N20 = imodel._wrap((2 * P19 + Cp) ^ f9, 20)
                y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
                W = imodel.end_word(k, y_m, digits=26, junk=True)
                del Cp, N20, y_m; gc.collect()
                sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
                sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
                del W; gc.collect()
                print(f"      -> 3.13M LP: 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})", flush=True)
        del P19, uP; gc.collect()


if __name__ == "__main__":
    if MODE in ("profile", "both"):
        run_profile_v4()
    if MODE in ("t8", "both"):
        run_t8_parity_ho_sweep()
