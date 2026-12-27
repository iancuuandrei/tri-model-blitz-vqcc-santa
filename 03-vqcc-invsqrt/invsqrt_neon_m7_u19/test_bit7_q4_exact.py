"""test_bit7_q4_exact.py — 3-second check on 447,323 uP:
  1. Does adding q4 = p(2,13)+p(3,12)+p(4,11)+p(5,10) (all in N[7..19], ZERO N[0..6] reads!) make c7_mis == 0?
  2. Does `c_12` separate 100% cleanly on (H8', L_out) with granularity 2 or 4?
  3. Exact 3-word formula for F_11(H8') -> ~40 Tof c_12 recovery (vs 185.7 Tof!)!
"""
from __future__ import annotations

import os
import sys
import numpy as np

sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\jakedamico-vqcc\docs\invsqrt\tools")
from check_ho_bit7_clean import signed_z


def eval_bit7_q4(P: np.ndarray, cube_bits: int = 5, mode: str = "q4", off: int = 0):
    z = signed_z(P)
    def p(i, j): return 1 - (z[i] ^ z[j])

    wa1 = p(4, 9) + (p(3, 9) << 1) + (p(2, 9) << 2) + (p(1, 9) << 3)
    wa2 = p(3, 10) + (p(2, 10) << 1) + (p(1, 10) << 2)
    wa3 = p(2, 11) + (p(1, 11) << 1) + p(1, 12)
    h5 = p(5, 9) + p(4, 10) + p(3, 11) + p(2, 12) + p(1, 13)
    if mode == "q4":
        q4 = p(2, 13) + p(3, 12) + p(4, 11) + p(5, 10)
        h_add = (2 * h5 + q4 + 2) >> 2
    elif mode == "q4_plus69":
        q5 = p(2, 13) + p(3, 12) + p(4, 11) + p(5, 10) + p(6, 9)
        h_add = (2 * h5 + q5 + 2) >> 2
    elif mode == "q4_all":
        q6 = p(2, 13) + p(3, 12) + p(4, 11) + p(5, 10) + p(6, 9) + p(7, 8)
        h_add = (2 * h5 + q6 + 2) >> 2
    elif mode == "h5_only":
        h_add = (h5 + 1) >> 1
    else:
        raise ValueError(mode)
    D_za = wa1 + wa2 + wa3 + h_add

    zb_pairs = np.zeros_like(P, dtype=np.int64)
    for i in range(1, 8):
        for j in range(i + 1, 9):
            if i + j <= 13:
                zb_pairs += p(i, j) << (13 - i - j)

    sh = 19 - cube_bits
    Hc = P >> sh
    Pc = (Hc << sh) + (1 << (sh - 1))
    cube_f = (Pc.astype(np.float64) ** 3) / (2.0 ** 51)
    cube_v = np.floor(cube_f + 0.5 * p(6, 8) + 0.5).astype(np.int64)

    tcr = -P.astype(np.float64) / (1 << 26)
    C_id = (1 << 27) * (tcr ** 2 - tcr ** 3)
    C_raw = D_za + zb_pairs + cube_v
    mb = int(round(float(np.mean(C_id - C_raw))))
    D_zb = zb_pairs + cube_v + mb + off
    return D_za, D_zb, C_id, mb


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    uP = np.load(os.path.join(base_dir, "_cache_uP_c18.npy"))
    N0 = (2 * uP) & ((1 << 20) - 1)
    lo7 = N0 & 127
    m5 = (N0 >> 7) & 31
    H8 = (N0 >> 12) & 255

    for mode in ("h5_only", "q4", "q4_plus69", "q4_all"):
        D_za, D_zb, C_id, mb = eval_bit7_q4(uP, cube_bits=5, mode=mode, off=0)
        C = D_za + D_zb
        err = C - C_id
        raw = 2 * uP + C
        wr = int(np.count_nonzero((raw < -(1 << 19)) | (raw >= (1 << 19))))
        coll = len(uP) - len(np.unique(raw))
        # Check c7 recovery (with sh_a = 16 so D_zb_s <= 2009 and D_za_s >= 16!):
        # Wait: check D_zb min! D_zb min is ~ -15 -> to make D_zb_s >= 0, we need sh_a NEGATIVE? No!
        # In stage_ho_c18, D_za_s = D_za + 14 and D_zb_s = D_zb - 14 (which is in [-29, 2011], so D_zb_s + 4096 in [4067, 6107],
        # meaning carry_out of (L_mid + D_zb_s + 4096) - 1 is in {0, 1} as long as L_mid + D_zb_s >= 0 ALWAYS!!).
        # Let's check min(L_mid + D_zb_s) when sh_a = 16 (D_za_s = D_za + 16, D_zb_s = D_zb - 16)!
        # Wait: at P = 0 (L_mid = 0 + D_za_s), we need D_za_s + D_zb_s = C >= 0!!
        # Check min(C)!
        s7 = lo7 + D_za
        lo7_m = s7 & 127
        c7 = s7 >> 7
        sm = m5 + c7
        m5_m = sm & 31
        co0 = sm >> 5
        P_post = ((H8 << 11) | (m5_m << 6) | (lo7_m >> 1))
        P_post = np.where(P_post >= (1 << 18), P_post - (1 << 19), P_post)
        D_za_post, _, _, _ = eval_bit7_q4(P_post, cube_bits=5, mode=mode, off=0)
        c7_pred = np.where(co0 == 1, 1, (lo7_m < D_za_post).astype(np.int64))
        c7_mis = int(np.count_nonzero(c7_pred != c7))
        # Also check c7_pred2 = co0 | (lo7_m < D_za_post) | ((lo7_m == D_za_post) & ((m5_m & 7) == 0))!
        c7_pred2 = np.where(co0 == 1, 1, ((lo7_m < D_za_post) | ((lo7_m <= D_za_post + 1) & ((m5_m & 7) == 0))).astype(np.int64))
        c7_mis2 = int(np.count_nonzero(c7_pred2 != c7))
        print(
            f"  mode={mode:10s}: C=[{C.min()},{C.max()}] D_za=[{D_za.min()},{D_za.max()}] D_zb=[{D_zb.min()},{D_zb.max()}] "
            f"err=[{err.min():+.2f},{err.max():+.2f}] rms={np.sqrt(np.mean(err**2)):.2f} wr={wr} coll={coll} c7_mis={c7_mis} (fix2={c7_mis2})",
            flush=True,
        )


if __name__ == "__main__":
    main()
