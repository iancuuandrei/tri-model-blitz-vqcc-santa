"""Scratch Exp 11c:
  1. Test `T10_f6 + r_rem` (ONLY 10 ANDs, NO s15!!) and `T8_f6` (8 ANDs!) on ALL 3,133,452 inputs!
  2. Synthesize & count exact ANDs for `DD7 LIFT` (6 vars -> 2 unsigned bits h0, h1) using ANF / degree analysis!
  3. Inspect exact ANF / structure of `DD7 RECOVER` (fold5 + u7 + u6 + c0 -> c1)!
"""
import sys, math
from pathlib import Path
import numpy as np

W44 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work")
E38 = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_astra_wave10_m6_dd_q35")
ASTRA = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\council_invsqrt\scripts_astra")
sys.path.insert(0, str(W44)); sys.path.insert(1, str(E38)); sys.path.insert(2, str(ASTRA))

import numeric as num44
from router import observable
from exception import offset
from fit import solve
import arithmetic as a38

N = 3133452; BS = 65536
CODE = np.array([0, 1, 2, 3], np.int64)
def price_rot(nrot, margin, baseT=2):
    if margin <= 0: return None
    eps = math.pi * margin / (2**64 * nrot)
    return (baseT + nrot * (0.56 * math.log2(1.0 / eps) + 5.3)) / 4.0

T = np.arange(-2048, 2048, dtype=np.int64)
X = (T + 0.5) * (2.0 ** -19)
ideal_C = (1 << 27) * ((1.0 - 2.0 * X) ** (-0.5) - 1.0 - X)
Z = [None] + [((T < 0).astype(np.int64) if i == 1 else ((~T >> (12 - i)) & 1)) for i in range(1, 13)]
t0 = T & 1

w11 = np.full(len(T), 512, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 11: w11 -= (Z[i] ^ Z[j]) << (11 - i - j)

p_l = [Z[1]^Z[11], Z[2]^Z[10], Z[3]^Z[9], Z[4]^Z[8], Z[5]^Z[7]]
q_l = [Z[1]^Z[12], Z[2]^Z[11], Z[3]^Z[10], Z[4]^Z[9], Z[5]^Z[8], Z[6]^Z[7]]
r_l = [Z[2]^Z[12], Z[3]^Z[11], Z[4]^Z[10], Z[5]^Z[9], Z[6]^Z[8]]
t15 = [Z[3]^Z[12], Z[4]^Z[11], Z[5]^Z[10], Z[6]^Z[9], Z[7]^Z[8]]
def maj(a, b, c): return (a & b) ^ (a & c) ^ (b & c)

# T10 (NO s15, 10 ANDs) + FREE 0-AND `r_rem = r0^r1^r2^r3^r4`!!
d0_n = maj(r_l[0], r_l[1], r_l[2]); rs_n = r_l[0]^r_l[1]^r_l[2]
d1_n = maj(rs_n, r_l[3], r_l[4]);   r_rem_n = rs_n ^ r_l[3] ^ r_l[4]   # 0 extra ANDs!!
c0 = maj(q_l[0], q_l[1], q_l[2]); qs0 = q_l[0]^q_l[1]^q_l[2]
c1 = maj(q_l[3], q_l[4], q_l[5]); qs1 = q_l[3]^q_l[4]^q_l[5]
c2_n = maj(qs0, qs1, d0_n); u75_a = qs0 ^ qs1 ^ d0_n
c3_n = u75_a & d1_n;        u75_n = u75_a ^ d1_n
k0 = maj(p_l[0], p_l[1], p_l[2]); ps0 = p_l[0]^p_l[1]^p_l[2]
k1 = maj(ps0, p_l[3], p_l[4]);    p_odd = ps0 ^ p_l[3] ^ p_l[4]
k2_n = maj(c0, c1, c2_n); cs_n = c0 ^ c1 ^ c2_n
k3_n = maj(cs_n, p_odd, c3_n); u15_n = cs_n ^ p_odd ^ c3_n
K_10 = k0 + k1 + k2_n + k3_n

# T13 (with s15, 13 ANDs) + FREE 0-AND `r_rem_w`!
e0 = maj(t15[0], t15[1], t15[2]); e1 = maj(t15[0]^t15[1]^t15[2], t15[3], t15[4])
d0_w = maj(r_l[0], r_l[1], r_l[2]); rs0 = r_l[0]^r_l[1]^r_l[2]
d1_w = maj(r_l[3], r_l[4], e0);     rs1 = r_l[3]^r_l[4]^e0
d2_w = maj(rs0, rs1, e1);           r_rem_w = rs0 ^ rs1 ^ e1  # 0 extra ANDs!!
c2_w = maj(d0_w, d1_w, d2_w); ds_w = d0_w ^ d1_w ^ d2_w
c3_w = maj(qs0, qs1, ds_w);   u75_w = qs0 ^ qs1 ^ ds_w
k2_w = maj(c0, c1, c2_w); cs_w = c0 ^ c1 ^ c2_w
k3_w = maj(cs_w, p_odd, c3_w); u15_w = cs_w ^ p_odd ^ c3_w
K_13 = k0 + k1 + k2_w + k3_w

# T8 (ONLY 8 ANDs!! Drop r3, r4 — keep only r0, r1, r2 -> 1 AND d0_8 = MAJ(r0,r1,r2), r_rem_8 = r0^r1^r2!!):
d0_8 = d0_n; r_rem_8 = rs_n
c2_8 = maj(qs0, qs1, d0_8); u75_8 = qs0 ^ qs1 ^ d0_8   # ONLY 1 AND (no c3_n!)
k2_8 = maj(c0, c1, c2_8); cs_8 = c0 ^ c1 ^ c2_8
k3_8 = cs_8 & p_odd;      u15_8 = cs_8 ^ p_odd          # 1 AND!
K_8 = k0 + k1 + k2_8 + k3_8  # Total = 1(d0) + 2(c0,c1) + 1(c2) + 2(k0,k1) + 2(k2,k3) = **8 ANDs**!!

def build_tab(K_m, u15, u75, r_rem, kbits=(1,2,3,4,5,6), sh=0.6, nonneg=True):
    treal = -3*K_m - 1.5*u15 - 0.75*u75 - 0.375*r_rem
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C + sh - 6*w11 - 2*treal)[idx == k])) for k in range(1 << len(kbits))])
    fc = np.rint(lut).astype(np.int64)
    def mk(fc_):
        f_half = fc_[idx] & 1
        b_tail = np.rint(-1.5*u15 - 0.75*u75 - 0.375*r_rem + 0.5*f_half - 0.5*t0).astype(np.int64)
        V = 3*w11 - 3*K_m + (fc_[idx] >> 1) + b_tail
        return 2 * V + t0
    C = mk(fc)
    while C[2036 + 2048] >= 3058:
        fc[0] -= 2; C = mk(fc)
    if nonneg:
        for b in range(len(fc)):
            while C[idx == b].min() < 0:
                fc[b] += 2; C = mk(fc)
    return C, fc

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32); p_r0 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a0, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 0); p0, _ = a38.div(d, 7, ~a0, 8, 18, 2, 0, 3)
    a7, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7); p7, _ = a38.div(d, 7, ~a7, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r0[sl] = p0; p_r7[sl] = p7
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

configs = [
    ("T8_f6_rrem (8 ANDs)",  K_8,  u15_8, u75_8,  r_rem_8, (1,2,3,4,5,6), 0.8),
    ("T10_f5_rrem (10 ANDs)",K_10, u15_n, u75_n,  r_rem_n, (1,2,3,4,5),   0.8),
    ("T10_f6_rrem (10 ANDs)",K_10, u15_n, u75_n,  r_rem_n, (1,2,3,4,5,6), 0.6),
    ("T10_f6_rrem (10 ANDs)",K_10, u15_n, u75_n,  r_rem_n, (1,2,3,4,5,6), 0.8),
    ("T10_f6_rrem (10 ANDs)",K_10, u15_n, u75_n,  r_rem_n, (1,2,3,4,5,6), 1.0),
    ("T13_f6_rrem (13 ANDs)",K_13, u15_w, u75_w,  r_rem_w, (1,2,3,4,5,6), 0.6),
    ("T13_f6_rrem (13 ANDs)",K_13, u15_w, u75_w,  r_rem_w, (1,2,3,4,5,6), 0.8),
]
win_C = None
for label, Km, u15, u75, rr, kb, sh in configs:
    C_tab, fc = build_tab(Km, u15, u75, rr, kb, sh, nonneg=True)
    e = C_tab - ideal_C
    for r1, p_all in [(7, p_r7), (0, p_r0)]:
        mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
        for i in range(0, N, BS):
            sl = slice(i, min(i + BS, N))
            x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
            k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
            p = p_all[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
            u = 2 * p + C_tab[(p >> 7) + 2048]
            ov += int(np.sum((u[3 if i==0 else 0:] >= 524288) | (u[3 if i==0 else 0:] < -524288)))
            u = np.clip(u, -524288, 524287)
            y, _ = num44.main(q, u)
            w = observable(y, np.where(x <= 3, 8, k))
            mask[sl] = w & ((1 << 33) - 1)
            err[sl] = ((w.astype(np.uint64) << 28) + (offset(x).astype(np.uint64) << 61) - tr_val[sl]).view(np.int64)
        err[:3] = 0
        fitres = solve(mask, err, tr_tol, 33, bound=1e13)
        m = int(fitres['fit']['margin'])
        crot = price_rot(33, m, baseT=2)
        print(f"  {label:23s} sh={sh:+.1f} r1={r1} rms={np.sqrt(np.mean(e**2)):.2f} | ov={ov} bad={fitres['fit']['bad']:6d} margin={m:11d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
        if m > 50_000_000 and win_C is None:
            win_C = (label, C_tab)
        if r1 == 7 and m > 0:
            break

if win_C:
    print(f"\n=== EXACT LIFT TRUTH TABLE FOR {win_C[0]} (6 vars: f3,f2,f1,f0,c1,c0 -> h1,h0) ===")
    C_tab = win_C[1]
    P_reach = np.unique(p_r7.astype(np.int64) ^ CODE[np.maximum(0, k_all.astype(np.int64) - 7)])
    Us = 2 * P_reach + C_tab[(P_reach >> 7) + 2048]
    T_pre = P_reach >> 7; T_post = Us >> 8
    carry = T_post - T_pre
    c0_v = carry & 1; c1_v = (carry >> 1) & 1; h_v = carry >> 2
    f_pre = ((T_pre ^ (T_pre >> 11)) >> 7) & 15
    f_post = ((T_post ^ (T_post >> 11)) >> 7) & 15
    tbl = {}
    for fp, c1_, c0_, hv in zip(np.r_[f_pre, f_post].tolist(), np.r_[c1_v, c1_v].tolist(), np.r_[c0_v, c0_v].tolist(), np.r_[h_v, h_v].tolist()):
        key = (fp << 2) | (c1_ << 1) | c0_
        assert key not in tbl or tbl[key] == hv
        tbl[key] = hv
    print(f"  Total distinct 6-bit keys: {len(tbl)}/64 (0 conflicts!)")
    for fp in range(16):
        vals = [tbl.get((fp<<2)|cc, -1) for cc in range(4)]
        print(f"    fold4={fp:04b} ({fp:2d}): c=(00,01,10,11) -> h={vals}")
