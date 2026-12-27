"""FIXED full-domain (3,133,452 inputs!) Pareto LP sweep of HO variants on work_cr using screen.dll!
Fixes:
1. Correct folded bits A, B, D = (t_bit ^ s) = (~zbit(2)^s, ~zbit(3)^s, ~zbit(4)^s) and verifies exact match with spec(8,13,4,-3,0)!
2. Prints t.wrap count and worst_x so we see IMMEDIATELY if a failure is a real precision error vs a single wrap!
3. Also tests `spec(8, 14, 4/5, sh, 0)` for 32-rotation feasibility AND tests every cheaper HO!
"""
import sys, math
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr")
sys.path.insert(0, r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\invsqrt_neon_q36_front_ho_sub59k\work_cr\vendor")
import numpy as np
from screen import Chart
from router import observable
from exception import offset, adjust_pre_div2
from numeric import main
from hsearch import spec

UNIT = 2.0 ** -64
def c_rot(margin, nrot=33):
    if margin <= 0:
        return 9999.0
    eps = math.pi * margin * UNIT / nrot
    return nrot * (0.56 * math.log2(1.0 / eps) + 5.3) / 4.0

t = Chart('root')
x255 = np.arange(1, 256, dtype=np.int64)
k255, q255, p255, _, _ = adjust_pre_div2(x255)
off255 = offset(x255).astype(np.uint64) << 61

t_idx = np.arange(-2048, 2048, dtype=np.int64)
def zbit(i):
    return (t_idx < 0).astype(np.int64) if i == 1 else (~t_idx >> (12 - i)) & 1

# VERIFY exact cubic formula vs spec(8,13,4,-3,0)!
s = zbit(1)
A = 1 ^ zbit(2) ^ s
B = 1 ^ zbit(3) ^ s
D = 1 ^ zbit(4) ^ s
g_bit = A ^ (A & B) ^ (B & D)
uc_exact = g_bit + 2 * (A & D) + 4 * (A & B)
cub_ours = np.where(s == 0, uc_exact, -uc_exact)
u_ref = sum((1 - 2 * zbit(j)) * 2.0 ** (19 - j) for j in range(1, 5))
cub_ref = np.rint(u_ref ** 3 / 2 ** 54).astype(np.int64)
assert np.array_equal(cub_ours, cub_ref), f"mismatch: {np.where(cub_ours != cub_ref)[0][:5]}"
print("EXACT CUBIC FORMULA VERIFIED: uc = g + 2*(A&D) + 4*(A&B) matches spec(8,13,4) 4096/4096!!", flush=True)

def build_custom(drop_pairs=(), cub_mode="exact4", shift=-3, parity=True, add_pairs=()):
    w = np.full(4096, 2048, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= 13 and (i, j) not in drop_pairs:
                w -= (zbit(i) ^ zbit(j)) << (13 - i - j)
    for i, j in add_pairs:
        w -= (zbit(i) ^ zbit(j)) << (13 - i - j)
    if cub_mode == "exact4":
        uc = g_bit + 2 * (A & D) + 4 * (A & B)
    elif cub_mode == "no_g":
        uc = 2 * (A & D) + 4 * (A & B)
    elif cub_mode == "no_g_p1":
        uc = 2 * (A & D) + 4 * (A & B) + A  # 0 extra ANDs! (0,0,0,0,1,3,5,7)!
    elif cub_mode == "only_y":
        uc = 4 * (A & B)
    elif cub_mode == "only_y_A":
        uc = 4 * (A & B) + 2 * A  # 0,0,0,0, 2,2,6,6 (ONLY 1 AND: A&B!)
    elif cub_mode == "only_y_A1":
        uc = 4 * (A & B) + A      # 0,0,0,0, 1,1,5,5 (ONLY 1 AND: A&B!)
    elif cub_mode == "only_y_AD":
        uc = 5 * (A & B) + A      # 0,0,0,0, 1,1,6,6 (ONLY 1 AND: A&B!)
    elif cub_mode == "only_y_6":
        uc = 6 * (A & B)          # 0,0,0,0, 0,0,6,6 (ONLY 1 AND: A&B!)
    elif cub_mode == "only_y_5":
        uc = 5 * (A & B)          # 0,0,0,0, 0,0,5,5 (ONLY 1 AND: A&B!)
    elif cub_mode == "lin_2A_2B":
        uc = 2 * A + 2 * B        # 0 ANDs! (0,0,2,2,2,2,4,4)
    elif cub_mode == "zero":
        uc = np.zeros(4096, dtype=np.int64)
    else:
        raise ValueError(cub_mode)
    cub = np.where(s == 0, uc, -uc)
    h = w + cub + shift
    if parity:
        h ^= (h ^ t_idx) & 1
    return h

def eval_ho(name, h_table, est_ho_delta=0.0, check_32=False):
    t.prepare(h_table.astype(np.int64), (0, 1, 3, 2), 4)
    wraps = t.wrap
    for i in range(0, 1048576, 65536):
        ix = slice(i, i + 65536)
        t.w[ix] = observable(t.w[ix] >> t.k[ix], t.k[ix])
    t.error = ((t.w.astype(np.uint64) << 28) - t.tar).view(np.int64)
    y255, _ = main(q255, 2 * p255 + h_table[(p255 >> 7) + 2048])
    t.w[:255] = observable(y255, k255)
    t.error[:255] = ((t.w[:255].astype(np.uint64) << 28) + off255 - t.tar[:255]).view(np.int64)
    res = t.lp(drop=0, mask=0, stop=False)[0]
    m33 = res['margin']
    cr33 = c_rot(m33, 33)
    drot = cr33 - 234.4914
    net = est_ho_delta + drot
    tag = "PASS" if (m33 > 0 and wraps == 0) else ("WRAP" if wraps > 0 else "FAIL")
    extra = ""
    if check_32 and m33 > 0:
        r32 = t.lp(drop=1, mask=0, stop=False)[0]
        m32 = r32['margin']
        extra = f" | m32={m32:+.1e} (cr32={c_rot(m32,32):.2f})" if m32 > 0 else f" | m32=FAIL({m32:+.1e})"
    print(f"  {name:38s}: {tag:4s} w={wraps:4d} m33={m33:+12.0f} wx={res['worst_x']:7d} cr33={cr33:7.2f} dHO={est_ho_delta:+6.2f} NET={net:+7.2f}{extra}", flush=True)

print("=== BASELINE ===", flush=True)
eval_ho("work_cr base", build_custom(), 0.0, check_32=True)

print("\n=== TEST 1: SIMPLIFY CUBIC (FIXED ORIENTATION!) ===", flush=True)
for cm, dho in [
    ("no_g", -2.0), ("no_g_p1", -2.0), ("only_y", -4.0), ("only_y_A", -4.0),
    ("only_y_A1", -4.0), ("only_y_AD", -4.0), ("only_y_5", -4.0), ("only_y_6", -4.0),
    ("lin_2A_2B", -8.0), ("zero", -10.0)
]:
    for sh in (-4, -3):
        eval_ho(f"cub={cm} sh={sh}", build_custom(cub_mode=cm, shift=sh), dho)

print("\n=== TEST 2: DROP PAIRS FROM col -1 / last_word ===", flush=True)
for nm, dp, cm, dho in [
    ("drop 1 w1 (6,7)", [(6,7)], "exact4", -1.0),
    ("drop 2 w1 (5,8),(6,7)", [(5,8),(6,7)], "exact4", -2.0),
    ("drop (5,7) [a in lw]", [(5,7)], "exact4", -2.0),
    ("drop (5,7) + only_y_A1", [(5,7)], "only_y_A1", -8.0),
    ("drop (5,7),(5,6) + only_y_A1", [(5,7),(5,6)], "only_y_A1", -18.0),
    ("drop (5,7),(5,6) + zero", [(5,7),(5,6)], "zero", -22.5),
]:
    for sh in (-4, -3):
        eval_ho(f"{nm} sh={sh}", build_custom(drop_pairs=dp, cub_mode=cm, shift=sh), dho)

print("\n=== TEST 3: HIGHER PRECISION (depth=14 -> 32-rot check!) ===", flush=True)
for cl in (4, 5):
    for sh in (-4, -3):
        eval_ho(f"spec(8,14,{cl},{sh},0)", spec(8, 14, cl, sh, 0), 0.0, check_32=True)
