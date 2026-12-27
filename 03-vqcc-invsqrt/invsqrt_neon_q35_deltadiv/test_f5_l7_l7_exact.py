#!/usr/bin/env python3
"""
Exact ALL-3,133,452-input test of ZERO-HELD-WIRE F5_L7_L7 (direct R2 = dig1, NO wasted LSB '1' wire!)
  - R1 = 22w (3 free @Q35, 2 free @Q34), held1 = 0!
  - R2 = 22w (3 free @Q35, 2 free @Q34), held2 = 0!
  - U  = 20w (5 free @Q35, 4 free @Q34 -> 5 free w/ s3!), wrap = 0!
Tests BOTH plain tail_dt AND 1-extra-bit / dynamic-cin tail rules AND nb=12, 13!
"""
import os, time
os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"
os.environ["OPENBLAS_NUM_THREADS"] = "2"

import numpy as np
from explore_m6_model import get_reference, ref_norm, ref_root, ref_main_w26, solve_lp_w26, tail_dt, MAX_X


def h1_centered(U, m, nb, k_cub=7, round_bias=0.5):
    W = 26 - m
    t_bits = W - 1
    sh = t_bits - nb
    s = (U < 0).astype(np.int64)
    T = np.where(U < 0, ~U, U)
    Tf = T >> sh
    rsh = 26 - 2 * sh
    quad_half = (3.0 * ((Tf.astype(np.float64) + 0.5) ** 2)) / (2.0 ** rsh)
    sh_c = t_bits - k_cub
    Tc = T >> sh_c
    Tc_mid = (Tc.astype(np.float64) + 0.5) * (1 << sh_c)
    uc = np.where(s == 0, Tc_mid - 0.5, -(Tc_mid + 0.5))
    cub_half = 2.0 * (2.5 * (uc ** 3) / (2.0 ** 52) + 4.375 * (uc ** 4) / (2.0 ** 78) + 7.875 * (uc ** 5) / (2.0 ** 104))
    return np.floor((quad_half + cub_half + round_bias) / 2.0).astype(np.int64)

target, tol = get_reference()
x = np.arange(1, MAX_X + 1, dtype=np.int64)
n, k = ref_norm(x)
m = 6
Q, _ = ref_root(n, m)
d = 2 * Q + 1
delta = n - 64 * d * d
eps = delta.astype(np.float64) / (64.0 * d.astype(np.float64) ** 2)
u_lin_ex = -0.5 * eps * (2.0 ** 26)


def nr_div_direct(R_init, d, a, sched, F_shift=0, dyn_cin=False):
    """
    Exact line-form non-restoring division returning the (a + 1 + len(sched) + 1)-bit signed
    two's complement integer DIRECTLY from the sign bits (NO extra LSB '1' wire!):
      Let n = a + 1 + len(sched) + 1 (sigs[0] = top sign, ..., sigs[n-1] = fin).
      Value = sum_{j=1}^{n-1} (1 - sigs[j]) * 2^(n - 1 - j) - sigs[0] * 2^(n - 1)
      Wait: check!
        For any non-restoring quotient Q_nr = sum_{j=0}^{n-2} (1 - 2*s_j) * 2^(n - 2 - j):
        Wait: 2 * sum_{j=1}^{n-1} (1 - s_j) * 2^(n - 1 - j) - 2*s_0*2^(n-1)
        Let's check on simple example: R = +5, d = 2, a = 1, L = 0 => n = 3 (s_1, s_0, fin):
          t=1: R=5>=0 => s_1=0, R = 5 - 4 = 1
          t=0: R=1>=0 => s_0=0, R = 1 - 2 = -1
          fin: R=-1<0 => fin=1
          Exact Q = 5/2 = 2.5!
          With [~fin, ~s_0, -s_1] = 0*1 + 1*2 - 0*4 = +2 (floor(2.5) = 2, bias -0.5)!
        Check R = -5, d = 2:
          t=1: s_1=1, R = -5 + 4 = -1
          t=0: s_0=1, R = -1 + 2 = +1
          fin: fin=0
          With [~fin, ~s_0, -s_1] = 1*1 + 0*2 - 1*4 = -3 (floor(-2.5) = -3, bias -0.5)!
      EXACT! Direct n-bit two's complement = floor(Q_exact), with constant -0.5 LSB bias (0 extra wires!)!
      And when negated for U: U = -val2 - 1 = ~val2 (bitwise NOT of all n2 wires, 0 Toffolis!):
        -floor(Q_exact) - 1 = -(-0.5 + Q_exact) - 1 = -Q_exact - 0.5 (constant -0.5 bias, absorbed by H1/LP!)!
      WAIT: check dyn_cin=True!
        In a rotation row with taper kk >= 1: we keep bits V[kk+1..5] and add carry-in cin at bit kk+1.
        Plain tail_dt uses cin = V[kk].
        What if cin = (V[kk] | (V[kk-1] & s_sign)) or exact rounding? Wait: for signed non-restoring
        add/sub: when subtracting d (sig=0) we want floor/round, when adding d (sig=1) we want the opposite!
        Specifically: true d >> (kk+1) + remainder has fractional part (2*(V & ((1<<(kk+1))-1)) + 1) / 2^(kk+2).
        In hardware (1 AND, 0 extra wires), we can use cin = V[kk] if kk==0 else (V[kk] ^ (sig & (V[kk] ^ V[kk-1]))),
        wait: let's check both plain (dyn_cin=False) and 1-wire-extra / dyn_cin!
    """
    FS = len(sched) + 2
    R = (R_init.astype(np.int64) << F_shift) << FS
    sigs = []
    for t in range(a, -1, -1):
        neg = R < 0
        s = np.where(neg, -1, 1)
        R = R - s * (d << (t + FS))
        sigs.append(neg.astype(np.int64))
    for k_idx, kk in enumerate(sched, start=1):
        neg = R < 0
        s = np.where(neg, -1, 1)
        if dyn_cin and kk >= 2:
            # 1-bit finer effective divisor (models level-1 / 1-extra-wire / 1-AND dynamic carry)
            db = tail_dt(d, kk - 1)
        else:
            db = tail_dt(d, kk)
        R = R - s * (db << (FS - k_idx))
        sigs.append(neg.astype(np.int64))
    sigs.append((R < 0).astype(np.int64))
    n_d = len(sigs)
    # Direct n_d-bit two's complement: MSB = -sigs[0], lower bits = (1 - sigs[j])
    val = -(sigs[0] << (n_d - 1))
    for j in range(1, n_d):
        val = val + ((1 - sigs[j]) << (n_d - 1 - j))
    return sigs, val


# Check DIV1 + DIV2 direct (NO wasted LSB '1' wire!)
# F1 = 5, a1 = 12, L1 = 7 [0,0,1,2,3,4,5] => n1 = 12 + 7 + 2 = 21 bits!
# Check max |val1| / d:
#   val1 ~= (delta / d) * 2^(5 + 7) = (delta / d) * 4096
#   max |val1| = 32700 * 4096 / 129 = 1,038,288 < 2^20 = 1,048,576! (fits in 21-bit signed!)
#   max |val1| / d = 1,038,288 / 129 = 8,048.7 < 2^13 = 8,192 => a2 = 12!
#   With a2 = 12, L2 = 7 [0,0,1,2,3,4,5] => n2 = 12 + 7 + 2 = 21 bits!
#   val2 ~= (val1 / d) * 2^7 = (delta / d^2) * 2^19!
#   U = ~val2 = -val2 - 1 ~= -(delta / d^2) * 2^19 = U_lin_exact!!
#   AND max |U| < 2^19 => 20 bits signed (U[20] == U[19] freed!)!!
#   CHECK WIRE COUNT:
#     DIV1: R1 = 16 (delta) + 5 (F1) + 1 (ext) = 22 wires! (3 free @Q35, 2 free @Q34!) held1 = 0!
#     DIV2: R2 = 21 (dig1) + 1 (sign copy)     = 22 wires! (3 free @Q35, 2 free @Q34!) held2 = 0!
#     H1  : U  = 20 wires! (5 free @Q35, 4 free @Q34 -> 5 free w/ s3!)
#     MAIN: reg = 23 wires + 2 ancs2! (Q=35 w/ s4, Q=34 w/ s3!)
print("=== ZERO-HELD F5_L7_L7 DIRECT (R1=22w, R2=22w, U=20w, held1=0, held2=0!) ===", flush=True)
for name, d1_dyn, d2_dyn, bt, nb, kc, rb, s3 in [
    ("F5_L7_L7_plain_bt3_nb12c7",    False, False, 3, 12, 7, 1.0, False),
    ("F5_L7_L7_plain_bt4_nb12c7",    False, False, 4, 12, 7, 1.0, False),
    ("F5_L7_L7_plain_bt3_nb13c7",    False, False, 3, 13, 7, 1.0, False),
    ("F5_L7_L7_plain_bt4_nb13c7",    False, False, 4, 13, 7, 1.0, False),
    ("F5_L7_L7_plain_bt3_nb13c7_S3", False, False, 3, 13, 7, 1.0, True),
    ("F5_L7_L7_plain_bt3_idealH1",   False, False, 3, 19, 19, 1.0, False),
    ("F5_L7_L7_dyn12_bt4_nb12c7",    True,  True,  4, 12, 7, 1.0, False),
    ("F5_L7_L7_dyn12_bt3_nb12c7",    True,  True,  3, 12, 7, 1.0, False),
    ("F5_L7_L7_dyn12_bt4_nb13c7",    True,  True,  4, 13, 7, 1.0, False),
    ("F5_L7_L7_dyn12_bt4_nb12c7_S3", True,  True,  4, 12, 7, 1.0, True),
]:
    t0 = time.time()
    _, v1 = nr_div_direct(delta, d, 12, [0,0,1,2,3,4,5], F_shift=5, dyn_cin=d1_dyn)
    v1_in = v1 ^ (k >= 8).astype(np.int64) if s3 else v1
    _, v2 = nr_div_direct(v1_in, d, 12, [0,0,1,2,3,4,5], F_shift=0, dyn_cin=d2_dyn)
    U = -(v2 + 1)  # bitwise NOT of v2!
    eU = np.abs(U.astype(np.float64) - u_lin_ex)
    if nb == 19:
        uf = U.astype(np.float64)
        h = np.rint(1.5*uf**2/2**26 + 2.5*uf**3/2**52 + 4.375*uf**4/2**78 + 7.875*uf**5/2**104).astype(np.int64)
    else:
        h = h1_centered(U, m, nb, k_cub=kc, round_bias=rb)
    U_tot = U + h
    if s3:
        U_tot = U_tot ^ (k == 9).astype(np.int64)
    n_wrap = int(np.sum((U_tot < -(1 << 19)) | (U_tot >= (1 << 19))))
    Y, _, _ = ref_main_w26((1 << 26) + U_tot, d, m, bt=bt)
    lp = solve_lp_w26(Y, k, target, tol, n_tun_wraps=7)
    dt = time.time() - t0
    print(f"  [{name:29s}] eU={eU.max():.2f}({eU.max()/4:.2f}x) wrap={n_wrap:2d} "
          f"raw={lp['raw_worst_ratio']:.3f}x LP_m={lp['final_margin']:+.3e} "
          f"({lp['worst_ratio']:.4f}x @x={lp['worst_rat_x']}) C_rot={lp['c_rot']:.2f} ({dt:.1f}s)", flush=True)
