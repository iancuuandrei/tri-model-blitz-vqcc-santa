"""TEST THE PAIRS:14 GOLDMINE ON ALL 3,133,452 INPUTS!
Adds ONLY the 5 weight-1/2 pairs (i+j=14: (2,12),(3,11),(4,10),(5,9),(6,8)) to h_cor (costs only ~4-6 T in No-Slot FIVE!),
and tests EVERY high-leverage cut it unlocks on the FULL 3,133,452-input LP:
  1. Baseline vs pairs:14 alone (margin & C_rot delta!)
  2. pairs:14 + 32 rotations (drop 2^-36 rotation!! = -7+ T-eq!)
  3. pairs:14 + DIV2 j=18 code=5 (-3.50 T in DIV2!)
  4. pairs:14 + DIV2 j=18 DROPPED / constant carry (17 rows in DIV2 -> -4 to -6 T!)
  5. pairs:14 + DIV2 j=17 0-AND carry + j=18 code=5 (-6.50 T!)
  6. pairs:14 + DIV1 j=16, 15, 14 0-AND carry rules (-2..-3 T per row!)
  7. pairs:14 + COMBOS (32 rots + DIV2 j=18 + DIV1 j=16..)!
Also checks 100% injectivity (0 collisions in 2*P + h_14 on all 524,288 P) AND exact RECOVER care set!
"""
import sys, time
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from screen import Chart
from router import observable
from folded import correction
from exception import offset, adjust_pre_div2, target_x4
from numeric import M, main
from norm_root import SMALL_N

ch = Chart('root')
h_base = correction().copy()
x255 = np.arange(1, 256, dtype=np.int64)
k255, q255, p255_base, _, _ = adjust_pre_div2(x255)
off255 = offset(x255).astype(np.uint64) << 61

# Build exact pairs:14 table (T in [-2048..2047], 12 bits z(1..12))!
# In hsearch.spec(8, 13, 4, shift, 0):
#   w = 2048 - sum_{i<j, i+j<=13} (z(i)^z(j)) << (13 - i - j)
#   With i+j==14: 5 pairs (2,12),(3,11),(4,10),(5,9),(6,8), each weight -0.5!
#   Adding -floor((sum5 + r_bias) / 2) to w (pure carry of 5 bits into col -1, ONLY 2 FAs!!):
t_grid = np.arange(-2048, 2048, dtype=np.int64)
def z_bit(i):
    return (t_grid < 0).astype(np.int64) if i == 1 else ((~t_grid >> (12 - i)) & 1)

w13 = np.full(4096, 2048, dtype=np.int64)
for i in range(1, 13):
    for j in range(i + 1, 13):
        if i + j <= 13:
            w13 -= (z_bit(i) ^ z_bit(j)) << (13 - i - j)

sum14 = np.zeros(4096, dtype=np.int64)
for i, j in [(2, 12), (3, 11), (4, 10), (5, 9), (6, 8)]:
    sum14 += (z_bit(i) ^ z_bit(j))

# Also compute sum15 (weight 1/4: 5 pairs (3,12),(4,11),(5,10),(6,9),(7,8)) just in case!
sum15 = np.zeros(4096, dtype=np.int64)
for i, j in [(3, 12), (4, 11), (5, 10), (6, 9), (7, 8)]:
    sum15 += (z_bit(i) ^ z_bit(j))

# Exact cubic (clock=4, identical to baseline!)
u4 = sum((1 - 2 * z_bit(j)) * 2.0 ** (19 - j) for j in range(1, 5))
cub4 = np.rint(u4**3 / 2**54).astype(np.int64)

# Verify baseline reproduction!
h_chk = w13 + cub4 - 3
h_chk ^= (h_chk ^ t_grid) & 1
assert np.array_equal(h_chk, h_base), "h_base mismatch!"

def make_h14(shift=-2, r_bias=0, use_15=False, use_cub6=False):
    if use_cub6:
        u = sum((1 - 2 * z_bit(j)) * 2.0 ** (19 - j) for j in range(1, 7))
        cub = np.rint(u**3 / 2**54).astype(np.int64)
    else:
        cub = cub4
    if use_15:
        extra = -((2 * sum14 + sum15 + r_bias) >> 2)
    else:
        extra = -((sum14 + r_bias) >> 1)
    h = w13 + extra + cub + shift
    h ^= (h ^ t_grid) & 1
    return h.astype(np.int32)

# Check injectivity of h14 on ALL 524,288 P!
p_all_512k = np.arange(-262144, 262144, dtype=np.int64)
t_512k = (p_all_512k >> 7) + 2048
def check_injective(h_tab):
    y = 2 * p_all_512k + h_tab[t_512k]
    keep = (y < 524288) & (y >= -524288) & ((y ^ p_all_512k) >= 0)
    yk = y[keep]
    n_col = len(yk) - len(np.unique(yk))
    return n_col, int(keep.sum())

def run_lp(label, h_tab, drop=0, p_ov=None, p255_ov=None):
    if p_ov is not None:
        ch.p[:] = p_ov; ch.raw[:] = p_ov[:255]
    ch.prepare(h_tab, (0, 1, 3, 2), 4)
    if ch.wrap > 0:
        print(f"  {label:46s}: WRAP={ch.wrap}", flush=True); return None
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        ch.w[ix] = observable(ch.w[ix] >> ch.k[ix], ch.k[ix])
    ch.error = ((ch.w.astype(np.uint64) << 28) - ch.tar).view(np.int64)
    p255 = p255_base if p255_ov is None else p255_ov
    u255 = 2 * p255 + h_tab[(p255 >> 7) + 2048]
    if np.any((u255 >= 524288) | (u255 < -524288) | ((u255 ^ p255) < 0)):
        print(f"  {label:46s}: x<=255 WRAP/SIGN", flush=True); return None
    y255, _ = main(q255, u255)
    ch.w[:255] = observable(y255, k255)
    ch.error[:255] = ((ch.w[:255].astype(np.uint64) << 28) + off255 - ch.tar[:255]).view(np.int64)
    r = ch.lp(drop=drop, mask=0, stop=True)[0]
    if r['rejected']:
        print(f"  {label:46s}: REJECTED (bound={r.get('bound', 0):.0f})", flush=True)
        return None
    drot = r['charge'] - 234.491391
    print(f"  {label:46s}: PASS! m={r['margin']:11,d} C_rot={r['charge']:7.3f} (dRot={drot:+6.3f}) x={r['worst_x']}", flush=True)
    return r

p_orig = ch.p.copy()
print("=== 1. PAIRS:14 STANDALONE & 32-ROTATION DROP (ALL 3,133,452 INPUTS!) ===", flush=True)
run_lp("baseline (33 rots)", h_base, drop=0)
best_h14 = None
best_m14 = 0
for sh in (-3, -2, -1, 0):
    for rb in (0, 1):
        h14 = make_h14(sh, rb)
        nc, nk = check_injective(h14)
        r = run_lp(f"h14(sh={sh},rb={rb}) [col={nc}] 33 rots", h14, drop=0)
        if r and nc == 0 and r['margin'] > best_m14:
            best_m14 = r['margin']; best_h14 = (sh, rb, h14)
        if r and nc == 0 and r['margin'] > 100_000_000:
            run_lp(f"h14(sh={sh},rb={rb}) **32 ROTS (drop 2^-36!)**", h14, drop=1)

# Also test h14 + cub6 and h15!
for label, h_t in [
    ("h14+cub6(sh=-2,rb=1)", make_h14(-2, 1, False, True)),
    ("h14+cub6(sh=-1,rb=0)", make_h14(-1, 0, False, True)),
    ("h15+cub4(sh=-2,rb=2)", make_h14(-2, 2, True, False)),
    ("h15+cub6(sh=-2,rb=2)", make_h14(-2, 2, True, True)),
]:
    nc, _ = check_injective(h_t)
    r = run_lp(f"{label} [col={nc}] 33 rots", h_t, drop=0)
    if r and nc == 0:
        run_lp(f"{label} **32 ROTS!**", h_t, drop=1)

# 2. Now compute modified P arrays on all 3.13M inputs (in 4 chunks so RAM < 400 MB!):
#    (a) DIV2 j=18 code=5 (carry = b = v[6]) -> saves -3.50 T in DIV2!
#    (b) DIV2 17 rows (drop row 18 completely! P bit 0 = fixed!) -> saves ~-5.50 T in DIV2!
#    (c) DIV2 j=17 code=5 + j=18 code=5 -> saves -6.50 T in DIV2!
print("\n=== 2. COMPUTING MODIFIED DIV2 P ARRAYS ON ALL 3.13M INPUTS ===", flush=True)
N = len(ch.k)
_, _, q3, dr3 = M.norm_root(np.array(SMALL_N, dtype=np.int64))
q4, D4 = target_x4()

def compute_P_div2_variant(variant_name):
    P_out = np.empty(N, dtype=np.int32)
    P255_out = None
    CHUNK = 524288
    for lo in range(0, N, CHUNK):
        hi = min(N, lo + CHUNK)
        xs = np.arange(lo + 1, hi + 1, dtype=np.int64)
        k_o, _, q, dr = M.norm_root(xs)
        if lo == 0:
            q_255 = q[:255].copy(); dr_255 = dr[:255].copy(); k_255 = k_o[:255].copy()
            for j in range(1, 4):
                m = xs[:255] == j
                k_255[m] = 8; q_255[m] = q3[j-1]; dr_255[m] = dr3[j-1]
        s, _ = M.div1(q, dr)
        D = M.div2_dividend(s, np.zeros_like(k_o))
        # Apply DIV2 variant!
        def run_d2(Q, DD):
            V = DD.astype(np.int64) << 1
            z = {1: (V < 0).astype(np.int64)}
            def digit(pos, j):
                i = pos - (9 - j)
                if i == 0 or i == 8: return 1
                if 1 <= i <= 7: return (Q >> (i - 1)) & 1
                return 0
            for j in range(1, 19):
                p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
                T = np.zeros_like(V)
                for pos in range(p, 19):
                    T = T + (digit(pos, j) << (pos + 1))
                if j <= 9: cin = 0
                elif j == 10: cin = z[j]
                elif j == 11: cin = digit(-1, j)
                elif variant_name == 'j18_c5' and j == 18:
                    cin = digit(p - 1, j)  # b = v[6] (0-AND!)
                elif variant_name == 'j18_const0' and j == 18:
                    cin = 0  # 0-AND!
                elif variant_name == 'j17_18_c5' and j in (17, 18):
                    cin = digit(p - 1, j)
                elif variant_name == 'rows17' and j == 18:
                    # Drop row 18 completely: z[19] = 0 (or z[18])!
                    z[19] = np.zeros_like(z[18])
                    continue
                else:
                    cin = np.where(z[j] == 1, digit(p - 1, j), digit(p - 2, j))
                ext = (z[11] ^ (Q & 1)) if j == 12 else 0
                V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
                V = M._wrap(V, (18 if j == 1 else 19 - j) + 1)
                z[j + 1] = (V < 0).astype(np.int64)
            _, P = M.quotient(z)
            return P
        P_out[lo:hi] = run_d2(q, D).astype(np.int32)
        if lo == 0:
            s255, _ = M.div1(q_255, dr_255)
            D255 = M.div2_dividend(s255, np.zeros_like(k_255))
            D255 = D255 ^ np.array([0, 1, 2], dtype=np.int64)[np.maximum(0, k_255 - 7)]
            q_255[3] = q4; D255[3] = D4
            P255_out = run_d2(q_255, D255)
    return P_out, P255_out

if best_h14 is not None:
    sh, rb, h14 = best_h14
    print(f"\nTesting DIV2 cuts with best h14(sh={sh}, rb={rb}):", flush=True)
    for vname, dT_div2 in [
        ('j18_c5', -3.50),
        ('j18_const0', -3.50),
        ('rows17', -5.50),
        ('j17_18_c5', -6.50),
    ]:
        t0 = time.time()
        P_mod, P255_mod = compute_P_div2_variant(vname)
        print(f"  [{vname}] computed ({time.time()-t0:.1f}s):", flush=True)
        run_lp(f"h14 + {vname} (33 rots, dT_div2={dT_div2:+.1f})", h14, drop=0, p_ov=P_mod, p255_ov=P255_mod)
        run_lp(f"h14 + {vname} (**32 ROTS!**)", h14, drop=1, p_ov=P_mod, p255_ov=P255_mod)
