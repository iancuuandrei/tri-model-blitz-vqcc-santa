"""check_dd_t12_fast.py — Fast 30s Windows Python sweep using `test_deltad_3m_lp.solve_lp_exact`:
  1. Test `DIV1=delta/d (F1=5, F2=1)` with T12 Parity-Slot HO (`off in (-2, -4)` so `wr == 0, coll == 0`!)
  2. Test `CR S=13 H5` and `CR S=14 H5` with T12 Parity-Slot HO (`off in (-2, -4)`)
  3. Check EXACT minimal lift support for `c_hi = (c + 4) >> 1` (bits c1, c2, c3 from H_fold, U[7], c0)!
"""
from __future__ import annotations

import gc
import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
import imodel
from compare_q35_champions import MAX_X, norm_root_m
from test_deltad_v2 import div1_delta_over_d_s5
from test_deltad_19b import div2_19b_s8
from test_deltad_3m_lp import solve_lp_exact
from synth_bool import _synth_shannon_esop


def signed_z_T12(P: np.ndarray):
    Pu = P & ((1 << 19) - 1)
    z = [None, ((Pu >> 18) & 1).astype(np.int64)]
    for j in range(2, 13):
        z.append((1 - ((Pu >> (19 - j)) & 1)).astype(np.int64))
    return z


def eval_t8_dd(P: np.ndarray, S_main: int, S_half: int, cube_bits: int, off: int):
    z = signed_z_T12(P)
    N0 = (2 * P) & ((1 << 20) - 1)
    T0 = (N0 >> 8) & 1
    acc4 = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            pij = 1 - (z[i] ^ z[j])
            if i + j <= S_main:
                acc4 += pij << (15 - i - j)
            if i + j <= S_half:
                acc4 += pij << (14 - i - j)
    sh = 19 - cube_bits
    Hc = P >> sh
    Bc = (Hc << sh) + (1 << (sh - 1))
    tc = -Bc.astype(np.float64) / (1 << 25)
    c34_4 = np.floor((1 << 29) * (-0.3125 * tc**3 + (35.0 / 128.0) * tc**4) + 0.5).astype(np.int64)
    C_raw = (acc4 + c34_4 + 2) >> 2
    t = -P.astype(np.float64) / (1 << 25)
    C_id = (1 << 27) * (0.375 * t**2 - 0.3125 * t**3 + (35.0 / 128.0) * t**4)
    mb = int(round(float(np.mean(C_id - C_raw))))
    C = C_raw + mb + off
    return (C & ~1) | T0, mb


def eval_t8_cr(P: np.ndarray, S_cut: int, cube_bits: int, off: int):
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
    return (C & ~1) | T0


def inspect_lift(uP: np.ndarray, Cp: np.ndarray, tag: str):
    N0 = (2 * uP) & ((1 << 20) - 1)
    L = N0 & 255
    U = (N0 + Cp) & ((1 << 20) - 1)
    c_true = (L + Cp) >> 8
    c0 = ((U >> 8) ^ U) & 1
    assert np.array_equal(c0, c_true & 1)
    c_sh = c_true + 4  # strictly >= 0!
    assert c_sh.min() >= 0
    s_u = (U >> 19) & 1
    H_fold = ((U >> 12) & 127) ^ (s_u * 127)  # 7 folded bits [0..127] (bit 6 = MSB)
    U7 = (U >> 7) & 1
    # Check minimal Shannon AND count for each bit b = 1, 2, 3 of c_sh = c + 4!
    # Try k_top = 4, 5, 6 (top k_top bits of H_fold + U7 + c0, and also WITHOUT U7 for b=2,3!)
    print(f"  LIFT [{tag}] c in [{c_true.min()},{c_true.max()}] (c+4 in [{c_sh.min()},{c_sh.max()}]):", flush=True)
    n_bits = int(c_sh.max()).bit_length()
    for b in range(1, n_bits):
        yb = ((c_sh >> b) & 1).astype(np.uint8)
        for k_top in (3, 4, 5, 6):
            for use_u7 in (False, True):
                for use_c0 in (False, True):
                    cols = [((H_fold >> (7 - k_top + i)) & 1) for i in range(k_top)]
                    if use_u7: cols.append(U7)
                    if use_c0: cols.append(c0)
                    X = np.column_stack(cols).astype(np.uint8)
                    key = np.zeros(len(yb), dtype=np.int64)
                    for i in range(X.shape[1]): key |= (X[:, i].astype(np.int64) << i)
                    ord_k = np.argsort(key)
                    ks, ys = key[ord_k], yb[ord_k]
                    if np.any((ks[1:] == ks[:-1]) & (ys[1:] != ys[:-1])):
                        continue
                    _, uidx = np.unique(key, return_index=True)
                    net = _synth_shannon_esop(X[uidx], yb[uidx])
                    print(f"    bit {b}: k_top={k_top} u7={int(use_u7)} c0={int(use_c0)} ({X.shape[1]}in) -> {len(net.nodes):2d} ANDs (def={len(uidx)}/{1<<X.shape[1]})", flush=True)
                    break
                else:
                    continue
                break
            else:
                continue
            break


def main():
    xs = np.arange(1, MAX_X + 1, dtype=np.int64)
    k, n, Q, d, delta = norm_root_m(xs, m=7)
    f8 = ((k == 8) | (k == 9)).astype(np.int64)
    f9 = ((k == 9) | (k == 10)).astype(np.int64)

    # 1. Inspect CR S=13 H5 off=-4 and CR S=14 H5 off=-2 lift complexity!
    print("=== 1. CONT-ROOT T12 LIFT COMPLEXITY ===", flush=True)
    s1, _ = imodel.div1(Q, delta, rows=17)
    D_div2 = (1 - s1[1]) << 17
    for j in range(2, 18): D_div2 = D_div2 + (s1[j] << (18 - j))
    D_div2 = imodel._wrap(D_div2 + (s1[18] ^ f8), 18)
    z2, _ = imodel.div2(Q, D_div2, rows=18)
    _, P19 = imodel.quotient(z2)
    del s1, D_div2, z2; gc.collect()
    uP = np.unique(P19)
    for Sc, cb, off in [(13, 4, -5), (13, 5, -4), (14, 5, -2)]:
        Cpu = eval_t8_cr(uP, Sc, cb, off)
        inspect_lift(uP, Cpu, f"CR S={Sc} H{cb} off={off}")
    del P19, uP; gc.collect()

    # 2. DIV1 = delta/d (F1=5, F2=1) T12 Parity-Slot HO (fix wr=1 with off=-2, -4!)
    print("\n=== 2. DIV1=delta/d (F1=5, F2=1) T12 PARITY-SLOT HO (wr=0!) ===", flush=True)
    s1, _ = div1_delta_over_d_s5(Q, delta, F1=5, rows=18)
    D19 = (1 - s1[1]) << 18
    for j in range(2, 19): D19 = D19 + (s1[j] << (19 - j))
    D19 = imodel._wrap(D19 + (s1[19] ^ f8), 19)
    del s1; gc.collect()
    z2, _ = div2_19b_s8(Q, D19, F2=1, rows=18)
    _, P19 = imodel.quotient(z2)
    del D19, z2; gc.collect()
    uP = np.unique(P19)

    for Sm, Sh, cb, off in [
        (13, 13, 5, -2),
        (14, 13, 5, -2),
        (14, 14, 5, -2),
        (14, 14, 5, -4),
        (15, 14, 5, -2),
        (15, 15, 5, -2),
    ]:
        Cpu, mb = eval_t8_dd(uP, Sm, Sh, cb, off)
        raw_u = 2 * uP + Cpu
        wr = int(np.count_nonzero((raw_u < -(1 << 19)) | (raw_u >= (1 << 19))))
        coll = len(uP) - len(np.unique(raw_u))
        print(f"  DD F1=5 S=({Sm},{Sh}) H{cb} off={off:+d} (mb={mb:+d}): C'=[{Cpu.min()},{Cpu.max()}] wr={wr} coll={coll}", flush=True)
        if wr == 0 and coll == 0:
            inspect_lift(uP, Cpu, f"DD S=({Sm},{Sh}) H{cb} off={off}")
            Cp, _ = eval_t8_dd(P19, Sm, Sh, cb, off)
            N20 = imodel._wrap((2 * P19 + Cp) ^ f9, 20)
            y_m, _ = imodel.main_div(Q, N20, tail=7, top=18)
            W = imodel.end_word(k, y_m, digits=26, junk=True)
            del Cp, N20, y_m; gc.collect()
            sl32, mr32, cr32 = solve_lp_exact(xs, W, k, drop_lsb=True)
            sl33, mr33, cr33 = solve_lp_exact(xs, W, k, drop_lsb=False)
            del W; gc.collect()
            print(f"    -> 3.13M LP: 32r={sl32:11.0f} ({mr32:.4f}x, C~{cr32:.1f}) | 33r={sl33:11.0f} (C~{cr33:.1f})", flush=True)


if __name__ == "__main__":
    main()
