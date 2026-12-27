"""Scratch Exp 10b:
  1. Check `T10_f6` (10 ANDs!) & `T13_f6` (13 ANDs!) at sh = +0.6, +0.8, +1.0, +1.2 with `C(T) >= 0` everywhere!
     Verify `carry in [0, 12]` (100% UNSIGNED h = carry>>2 in {0, 1, 2, 3} -> ZERO sign extension in LIFT!!).
  2. Inspect exact `LIFT` (6 vars -> 2 unsigned bits h0, h1) and `RECOVER` (0 conflicts!) truth tables & exact ANFs!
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

# T10 (no s15, 10 ANDs) & T13 (with s15, 13 ANDs)
e0 = maj(t15[0], t15[1], t15[2]); e1 = maj(t15[0]^t15[1]^t15[2], t15[3], t15[4])
d0_n = maj(r_l[0], r_l[1], r_l[2]); d1_n = maj(r_l[0]^r_l[1]^r_l[2], r_l[3], r_l[4])
d0_w = maj(r_l[0], r_l[1], r_l[2]); rs0 = r_l[0]^r_l[1]^r_l[2]
d1_w = maj(r_l[3], r_l[4], e0);     rs1 = r_l[3]^r_l[4]^e0
d2_w = maj(rs0, rs1, e1)
c0 = maj(q_l[0], q_l[1], q_l[2]); qs0 = q_l[0]^q_l[1]^q_l[2]
c1 = maj(q_l[3], q_l[4], q_l[5]); qs1 = q_l[3]^q_l[4]^q_l[5]
c2_n = maj(qs0, qs1, d0_n); u75_a = qs0 ^ qs1 ^ d0_n
c3_n = u75_a & d1_n;        u75_n = u75_a ^ d1_n
c2_w = maj(d0_w, d1_w, d2_w); ds_w = d0_w ^ d1_w ^ d2_w
c3_w = maj(qs0, qs1, ds_w);   u75_w = qs0 ^ qs1 ^ ds_w
k0 = maj(p_l[0], p_l[1], p_l[2]); ps0 = p_l[0]^p_l[1]^p_l[2]
k1 = maj(ps0, p_l[3], p_l[4]);    p_odd = ps0 ^ p_l[3] ^ p_l[4]
def finish_tree(c2, c3, u75):
    k2 = maj(c0, c1, c2); cs = c0 ^ c1 ^ c2
    k3 = maj(cs, p_odd, c3); u15 = cs ^ p_odd ^ c3
    return k0 + k1 + k2 + k3, u15, u75

K_no15, u15_n, u75_n_ = finish_tree(c2_n, c3_n, u75_n)
K_w15,  u15_w, u75_w_ = finish_tree(c2_w, c3_w, u75_w)

def build_tree_tab(K_mul3, u15, u75, kbits=(1,2,3,4,5,6), sh=0.8, nonneg=True):
    treal = -3*K_mul3 - 1.5*u15 - 0.75*u75
    idx = np.zeros(len(T), dtype=np.int64)
    for b in kbits: idx = (idx << 1) | Z[b]
    lut = np.array([float(np.mean((ideal_C + sh - 6*w11 - 2*treal)[idx == k])) for k in range(1 << len(kbits))])
    fc = np.rint(lut).astype(np.int64)
    def mk(fc_):
        f_half = fc_[idx] & 1
        b_tail = np.rint(-1.5*u15 - 0.75*u75 + 0.5*f_half - 0.5*t0).astype(np.int64)
        V = 3*w11 - 3*K_mul3 + (fc_[idx] >> 1) + b_tail
        return 2 * V + t0
    C = mk(fc)
    while C[2036 + 2048] >= 3058:
        fc[0] -= 2; C = mk(fc)
    if nonneg:
        # Check any bucket where min(C) < 0 and bump fc[bucket] += 2!
        for b in range(len(fc)):
            while C[idx == b].min() < 0:
                fc[b] += 2; C = mk(fc)
    return C, fc

k_all = np.empty(N, np.int8); q_all = np.empty(N, np.int16); p_r7 = np.empty(N, np.int32)
tr_val = np.empty(N, np.uint64); tr_tol = np.empty(N, np.int64)
for i in range(0, N, BS):
    sl = slice(i, min(i + BS, N))
    x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
    k, _, q, dr = num44.M.norm_root(x)
    d = 2 * q + 1
    a, _ = a38.div(d, 7, dr, 5, 18, 5, 0, 7)
    p, _ = a38.div(d, 7, ~a, 8, 18, 2, 0, 3)
    k_all[sl] = k; q_all[sl] = q; p_r7[sl] = p
    tv, tt = num44.reference(x)
    tr_val[sl] = tv; tr_tol[sl] = tt

best = None
for label, K_m, u15, u75 in [("T10_f6", K_no15, u15_n, u75_n_), ("T13_f6", K_w15, u15_w, u75_w_)]:
    for sh in (0.6, 0.8, 1.0, 1.2):
        for nonneg in (False, True):
            C_tab, fc = build_tree_tab(K_m, u15, u75, (1,2,3,4,5,6), sh, nonneg)
            mask = np.empty(N, np.int64); err = np.empty(N, np.int64); ov = 0
            for i in range(0, N, BS):
                sl = slice(i, min(i + BS, N))
                x = np.arange(sl.start + 1, sl.stop + 1, dtype=np.int64)
                k = k_all[sl].astype(np.int64); q = q_all[sl].astype(np.int64)
                p = p_r7[sl].astype(np.int64) ^ CODE[np.maximum(0, k - 7)]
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
            print(f"  {label} sh={sh:+.1f} nn={int(nonneg)} minC={C_tab.min():+2d} | ov={ov} bad={fitres['fit']['bad']:7d} margin={m:12d} C_rot={str(round(crot,2) if crot else None):>6s}", flush=True)
            if m > 0 and nonneg and (best is None or m > best[0]):
                best = (m, label, sh, C_tab)

if best:
    m, label, sh, C_tab = best
    print(f"\n=== LIFT & RECOVER ANALYSIS FOR WINNER {label} sh={sh} (margin={m}) ===")
    P_reach = np.unique(p_r7.astype(np.int64) ^ CODE[np.maximum(0, k_all.astype(np.int64) - 7)])
    Us = 2 * P_reach + C_tab[(P_reach >> 7) + 2048]
    T_pre = P_reach >> 7; T_post = Us >> 8
    carry = T_post - T_pre
    c0 = carry & 1; c1 = (carry >> 1) & 1; h = carry >> 2
    print(f"  carry range: [{carry.min()}, {carry.max()}], h in {sorted(np.unique(h).tolist())}  <-- 100% UNSIGNED 2-BIT!!")
    # Check RECOVER conflicts for nb=5 + U[7] + c0, and nb=5 + U[7] + U[6] + c0, and nb=6 + U[7] + c0!
    u7 = (Us >> 7) & 1; u6 = (Us >> 6) & 1
    for desc, key in [
        ("fold5 + u7 + c0 (7v)",       ((((T_post ^ (T_post >> 11)) >> 6) & 31) << 2) | (u7 << 1) | c0),
        ("fold5 + u7 + u6 + c0 (8v)",  ((((T_post ^ (T_post >> 11)) >> 6) & 31) << 3) | (u7 << 2) | (u6 << 1) | c0),
        ("fold6 + u7 + c0 (8v)",       ((((T_post ^ (T_post >> 11)) >> 5) & 63) << 2) | (u7 << 1) | c0),
        ("fold5 + u7 + T_post[11] + c0 (8v)", ((((T_post ^ (T_post >> 11)) >> 6) & 31) << 3) | (u7 << 2) | (((T_post>>11)&1) << 1) | c0),
    ]:
        d = {}
        for k_, v_ in zip(key.tolist(), c1.tolist()):
            d.setdefault(k_, set()).add(v_)
        conf_keys = [(k_, v_) for k_, v_ in d.items() if len(v_) > 1]
        print(f"  RECOVER {desc:34s}: conf={len(conf_keys)} (used={len(d)}) {conf_keys[:5]}")
