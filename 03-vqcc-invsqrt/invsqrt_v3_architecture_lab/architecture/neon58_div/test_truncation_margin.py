import sys, math
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "fusion36"))
sys.path.insert(0, str(ROOT / "fusion36" / "vendor"))

import imodel
from oracle import config
from folded import correction
from idle import adjusted
from router import observable
from exception import offset, adjust_pre_div2
from vendor.norm_root import SMALL_N

# Test on 100,000 inputs including all x<=8192 and dyadic boundaries!
rng = np.random.default_rng(2026)
x = np.unique(np.r_[
    np.arange(1, 8193, dtype=np.int64),
    rng.integers(1, 3133453, 100000, dtype=np.int64),
    [4**j + d for j in range(1, 11) for d in range(-16, 17)],
])
x = x[(x >= 1) & (x <= 3133452)]
print(f"Testing on {len(x)} inputs...")

# Exact target 1/sqrt(x) in 2^64 ticks and allowed tolerance 2^-24 / sqrt(x)
# Use high precision float64 (53 bits, relative err ~1e-16, vs 2^-24 ~ 6e-8 -> plenty for screening!)
inv_sqrt = 1.0 / np.sqrt(x.astype(np.float64))
target_ticks = np.where(x == 1, 0, np.round(inv_sqrt * (2.0**64))).astype(np.uint64)
tol_ticks = inv_sqrt * (2.0**40)  # 2^-24 * 2^64 / sqrt(x)

coeff = config("root")

def eval_phase(k_route, q_in, P, label):
    h_cor = correction()
    u = 2 * P + h_cor[(P >> 7) + 2048]
    if u.min() < -524288 or u.max() >= 524288:
        print(f"[{label}] OUT OF RANGE u: [{u.min()}, {u.max()}]")
        return
    y, r = adjusted(q_in, u, k_route)
    w = observable(y, k_route)
    # Compute phase using current coeff
    ang = np.zeros(len(x), dtype=np.uint64)
    for i in range(36):
        ang += np.uint64(1 << (28 + i)) * ((w >> i) & 1).astype(np.uint64)
        if i < 33:
            ang += np.uint64(coeff["delta"][i] % (1 << 64)) * ((w >> i) & 1).astype(np.uint64)
    ang += np.uint64(coeff["bias"] % (1 << 64))
    ang += offset(x).astype(np.uint64) << 61
    # Signed error mod 2^64
    err = (ang - target_ticks).view(np.int64).astype(np.float64)
    ratio = np.abs(err) / tol_ticks
    margin = tol_ticks - np.abs(err)
    fails = int(np.sum(margin <= 0))
    print(f"[{label:30s}] max_ratio={ratio.max():.6f}  min_margin={margin.min():14.1f}  fails={fails:6d}  worst_x={x[np.argmax(ratio)]}")
    return ratio, margin, w

# 0. Baseline fusion36
k_route, q_in, P_base, D_base, k_orig = adjust_pre_div2(x)
eval_phase(k_route, q_in, P_base, "BASE fusion36")

# 1. DIV2 j=18 variants (keep DIV1 identical!)
def run_div2_variant(q_in, D_in, j18_mode):
    V = D_in.astype(np.int64) << 1
    z = {1: (V < 0).astype(np.int64)}
    def d2_digit(pos, j):
        i = pos - (9 - j)
        if i == 0 or i == 8: return np.ones_like(V)
        if 1 <= i <= 7: return (q_in >> (i - 1)) & 1
        return np.zeros_like(V)
    for j in range(1, 19):
        p = (9 - j) if j <= 9 else (0 if j <= 11 else -1)
        T = np.zeros_like(V)
        for pos in range(p, 19):
            T = T + (d2_digit(pos, j) << (pos + 1))
        if j <= 9: cin = 0
        elif j == 10: cin = z[j]
        elif j == 11: cin = d2_digit(-1, j)
        elif j < 18: cin = np.where(z[j] == 1, d2_digit(p - 1, j), d2_digit(p - 2, j))
        else:
            if j18_mode == "v6": cin = d2_digit(p - 1, j)
            elif j18_mode == "v5": cin = d2_digit(p - 2, j)
            elif j18_mode == "0": cin = 0
            elif j18_mode == "1": cin = 1
            elif j18_mode == "z18": cin = z[18]
        ext = (z[11] ^ (q_in & 1)) if j == 12 else 0
        V = V + ext - (1 - 2 * z[j]) * (T + (cin << (p + 1)))
        V = imodel._wrap(V, (18 if j == 1 else 19 - j) + 1)
        z[j + 1] = (V < 0).astype(np.int64)
    _, P = imodel.quotient(z)
    return P

for m in ("v6", "v5", "0", "1", "z18"):
    P_v = run_div2_variant(q_in, D_base, m)
    eval_phase(k_route, q_in, P_v, f"DIV2 j18={m}")

# 2. DIV1 F1=4 variants (NO r[-5] wire AT ALL!)
k0, n0, q0, delta0 = imodel.norm_root(x)
for idx_s, val in enumerate(SMALL_N, 1):
    m = (x == idx_s)
    if np.any(m):
        k0[m] = 8; n0[m] = val
        npr = val >> 6; rem = ((npr >> 14) & 3) - 1; qq = 1
        for j in range(6, -1, -1):
            pair = (npr >> (2 * j)) & 3
            rem = 4 * rem + pair + 4 * qq + 3 if rem < 0 else 4 * rem + pair - 4 * qq - 1
            qq = 2 * qq + int(rem >= 0)
        q0[m] = qq; delta0[m] = val - (8 * qq + 4) ** 2

def run_div1_f1_4(cin_mode, start_drop=7, use_j18_v6=False):
    # If start_drop == 7: never allocate r[-5] at all (F1=4)!
    # If start_drop > 7: allocate r[-5] at j=7..start_drop-1, then drop? (Actually start_drop=7 is cleanest!)
    F1 = 4
    U = imodel._wrap(delta0.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (q0 >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            cin = s[6]
        else:
            if cin_mode == "mux_-6_-5":
                cin = np.where(s[j] == s[6], dig(-6, j), dig(-5, j))
            elif cin_mode == "dig_-5":
                cin = dig(-5, j)
            elif cin_mode == "mux_s5":
                cin = np.where(s[j] == s[5], dig(-6, j), dig(-5, j))
            elif cin_mode == "mux_sj":
                cin = np.where(s[j] == 1, dig(-5, j), dig(-6, j))
            elif cin_mode == "s_j":
                cin = s[j]
            elif cin_mode == "half_round":
                # exact rounding of dropped bits < -4: bit -5 of T is dig(-5, j)
                # wait: in exact root, remainder has bit -5 = s6^s5 at j=7!
                cin = np.where(s[j] == 1, dig(-5, j), 1 ^ dig(-5, j))
            elif cin_mode == "mux_inv":
                cin = np.where(s[j] == s[6], dig(-5, j), dig(-6, j))
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        elif j == 7: ext = (s[6] ^ s[4]) << (F1 - 4)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    # Apply FOLD_K CODE=(0,1,2) identically to adjust_pre_div2!
    v = (1 - s[1]) << 17
    for j in range(2, 18):
        v = v + (s[j] << (18 - j))
    v = v + s[18]
    # Note: for k==8 XOR 1 (bit 0), for k==9 XOR 2 (bit 1)! Wait check adjust_pre_div2!
    v = v ^ np.where(k0 == 8, 1, np.where(k0 == 9, 2, 0))
    D = imodel._wrap(v, 18)
    if use_j18_v6:
        P = run_div2_variant(q0, D, "v6")
    else:
        _, P = imodel.quotient(imodel.div2(q0, D, rows=18)[0])
    return P

# Wait: verify our FOLD_K formula matches D_base on baseline!
s_b, _ = imodel.div1(q0, delta0, rows=17)
vb = (1 - s_b[1]) << 17
for j in range(2, 18): vb = vb + (s_b[j] << (18 - j))
vb = vb + s_b[18]
vb = vb ^ np.where(k0 == 8, 1, np.where(k0 == 9, 2, 0))
Db_chk = imodel._wrap(vb, 18)
print("Check D_base match:", np.sum(Db_chk != D_base), "diffs (x values:", x[Db_chk != D_base][:10], ")")

for mode in ("mux_-6_-5", "dig_-5", "mux_sj", "mux_inv", "s_j"):
    P4 = run_div1_f1_4(mode)
    eval_phase(k_route, q0, P4, f"DIV1 F1=4 ({mode})")

# Also check DIV1 F1=3 (dropping BOTH r[-5] and r[-4]!)
def run_div1_f1_3(cin_mode):
    F1 = 3
    U = imodel._wrap(delta0.astype(np.int64) << F1, 15 + F1)
    s = {1: (U < 0).astype(np.int64)}
    b = {}
    low = {1: 2, 2: 0, 3: 1, 4: 0, 5: -2, 6: -3}
    def dig(pos, j):
        if pos == 13 - j: return np.ones_like(U)
        i = pos - 6 + j
        if 0 <= i <= 6: return (q0 >> i) & 1
        i = 6 - j - pos
        if 1 <= i <= j: return b[i]
        return np.zeros_like(U)
    for j in range(1, 18):
        b[j] = 1 - s[j]
        p = low.get(j, -F1)
        T = np.zeros_like(U)
        for pos in range(p, 14 - j):
            T = T + (dig(pos, j) << (pos + F1))
        if j <= 2:
            T = T + ((1 + 2 * s[j]) << (2 * (2 - j) + F1)); cin = 0
        elif j <= 5:
            cin = dig(p - 1, j)
        elif j == 6:
            cin = s[6]
        else:
            if cin_mode == "dig_-4": cin = dig(-4, j)
            elif cin_mode == "mux_-5_-4": cin = np.where(s[j] == s[6], dig(-5, j), dig(-4, j))
            elif cin_mode == "s_j": cin = s[j]
        ext = 0
        if j == 5: ext = ((1 ^ s[4] ^ s[3]) << (F1 - 1)) + (1 << (F1 - 2))
        elif j == 6: ext = (1 ^ s[5] ^ s[4]) << (F1 - 3)
        U = U + ext - (1 - 2 * s[j]) * (T + (cin << (p + F1)))
        U = imodel._wrap(U, 15 - j + F1)
        s[j + 1] = (U < 0).astype(np.int64)
    v = (1 - s[1]) << 17
    for j in range(2, 18): v = v + (s[j] << (18 - j))
    v = v + s[18]
    v = v ^ np.where(k0 == 8, 1, np.where(k0 == 9, 2, 0))
    D = imodel._wrap(v, 18)
    _, P = imodel.quotient(imodel.div2(q0, D, rows=18)[0])
    return P

for mode in ("dig_-4", "mux_-5_-4", "s_j"):
    P3 = run_div1_f1_3(mode)
    eval_phase(k_route, q0, P3, f"DIV1 F1=3 ({mode})")
