"""Ultra-fast full-domain (3,133,452 inputs!) Pareto LP sweep of HO variants on work_cr using screen.dll!
Tests:
1. Exact reproduction of work_cr baseline: spec(8, 13, 4, -3, 0) -> margin 71,998,893, C_rot = 234.4914 T-eq.
2. ALL cheaper HO variants (trading margin 72M -> 10M-50M for -4 to -22 T in HO, like V30 HO=120 / C_rot=239!):
   - drop g_w (cube_low, -2 to -4 T), replace g_w with affine (A, B, D, 0, 1)
   - drop x (cube bit1, -2 T), drop y, drop (a=(5,7)), drop (b=(5,6)), drop ALL of last_word (-22.5 T!)
   - simplify last_word to 1-AND or 2-AND (clock=2, clock=3, custom 1-AND/2-AND cubic!)
   - drop col -1 carries (drop 1, 2, 3, 4 carries from {c4, ma, mb, mabz} -> -2 to -10 T!)
   - drop top/bottom pairs of depth=13 (e.g. (5,8), (6,7), (4,9), (3,10), (2,11), (1,12), (5,7), (4,8), ...)
   - scan shifts (-6..+2) and BOTH 33-rot and 32-rot!
3. Also test depth=14 (`spec(8, 14, 4/5, shift, 0)`) for 32-rot feasibility!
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

# Initialize Chart once (loads 3.13M targets/tols/div1/div2 into C++ memory!)
t = Chart('root')
x255 = np.arange(1, 256, dtype=np.int64)
k255, q255, p255, _, _ = adjust_pre_div2(x255)
off255 = offset(x255).astype(np.uint64) << 61

def eval_ho(name, h_table, est_ho_delta=0.0, check_32=False):
    # Check overflow on 2*p + h on x=1..255 first? Chart.prepare checks all 3.13M!
    try:
        t.prepare(h_table.astype(np.int64), (0, 1, 3, 2), 4)
    except Exception as e:
        print(f"  {name:42s}: PREPARE_ERR {e}")
        return None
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
    tag = "PASS" if m33 > 0 else "FAIL"
    extra = ""
    if check_32 and m33 > 0:
        r32 = t.lp(drop=1, mask=0, stop=False)[0]
        m32 = r32['margin']
        extra = f" | m32={m32:+.1e} (cr32={c_rot(m32,32):.2f})" if m32 > 0 else f" | m32=FAIL({m32:+.1e})"
    print(f"  {name:42s}: {tag} m33={m33:+12.0f} cr33={cr33:7.2f} dHO={est_ho_delta:+6.2f} dRot={drot:+6.2f} NET={net:+6.2f}{extra}", flush=True)
    return m33, cr33, net

# Helper to build custom h_table on t_idx = -2048..2047 (P >> 7)
t_idx = np.arange(-2048, 2048, dtype=np.int64)
def zbit(i):
    return (t_idx < 0).astype(np.int64) if i == 1 else (~t_idx >> (12 - i)) & 1

def build_custom(drop_pairs=(), cub_mode="exact4", shift=-3, parity=True, force_c0=None):
    w = np.full(4096, 2048, dtype=np.int64)
    for i in range(1, 13):
        for j in range(i + 1, 13):
            if i + j <= 13 and (i, j) not in drop_pairs:
                w -= (zbit(i) ^ zbit(j)) << (13 - i - j)
    # Cubic modes:
    s = zbit(1)
    A = zbit(2) ^ s
    B = zbit(3) ^ s
    D = zbit(4) ^ s
    # Remember signed cubic in exact4:
    #   unsigned = 0,0,0,1,1,3,4,7 for (A,B,D)=0..7 (index = 4*A + 2*B + D)
    #   signed = +unsigned if s==0 else -unsigned (actually check hsearch.py!)
    if cub_mode == "exact4":
        u = sum((1 - 2 * zbit(j)) * 2.0 ** (19 - j) for j in range(1, 5))
        cub = np.rint(u ** 3 / 2 ** 54).astype(np.int64)
    elif cub_mode == "no_g":
        # drop bit 0 (g_w) of unsigned cubic: 0,0,0,0,0,2,4,6 -> 2*(A&D) + 4*(A&B) (actually 0,0,0,0,0,2,4,6!)
        # Signed: (1 - 2*s) * (2*(A&D) + 4*(A&B)) -> wait: check exact sign in last_word:
        # In last_word, unsigned = g + 2*(A&D) + 4*(A&B) = 0,0,0,1,1,3,4,7!
        # Wait: (A,B,D)=011 -> g=1, A&D=0, A&B=0 -> 1. (1,0,0)->1. (1,0,1)->1+2=3. (1,1,0)->4. (1,1,1)->1+2+4=7!
        # EXACT!! unsigned_exact4 = g + 2*(A&D) + 4*(A&B)!
        # Dropping g gives 2*(A&D) + 4*(A&B) (signed: (1 - 2*s) * (2*(A&D) + 4*(A&B)))!
        uc = 2 * (A & D) + 4 * (A & B)
        cub = np.where(s == 0, uc, -uc)
    elif cub_mode == "only_y":
        # ONLY 4*(A & B) (1 AND! drops g AND x!)
        uc = 4 * (A & B)
        cub = np.where(s == 0, uc, -uc)
    elif cub_mode == "only_y_lin":
        # 4*(A&B) + 2*A (1 AND + linear!)
        uc = 4 * (A & B) + 2 * A
        cub = np.where(s == 0, uc, -uc)
    elif cub_mode == "only_y_half":
        # 5*(A&B) or 6*(A&B) (1 AND!)
        uc = 6 * (A & B)
        cub = np.where(s == 0, uc, -uc)
    elif cub_mode == "lin_A":
        # 0 ANDs: 4*A (linear in folded A!)
        uc = 4 * A
        cub = np.where(s == 0, uc, -uc)
    elif cub_mode == "zero":
        cub = np.zeros(4096, dtype=np.int64)
    elif cub_mode == "clock3":
        u = sum((1 - 2 * zbit(j)) * 2.0 ** (19 - j) for j in range(1, 4))
        cub = np.rint(u ** 3 / 2 ** 54).astype(np.int64)
    else:
        raise ValueError(cub_mode)
    h = w + cub + shift
    if parity:
        h ^= (h ^ t_idx) & 1
    return h

print("=== BASELINE ===", flush=True)
eval_ho("work_cr base spec(8,13,4,-3,0)", spec(8, 13, 4, -3, 0), 0.0, check_32=True)

print("\n=== TEST 1: DROP g_w / SIMPLIFY CUBIC (sweep shifts!) ===", flush=True)
for cm, dho in [("no_g", -2.0), ("only_y", -4.0), ("only_y_lin", -4.0), ("only_y_half", -4.0), ("clock3", -4.0), ("lin_A", -8.0), ("zero", -10.0)]:
    for sh in (-4, -3, -2, -1):
        eval_ho(f"cub={cm} sh={sh}", build_custom(cub_mode=cm, shift=sh), dho)

print("\n=== TEST 2: DROP WEIGHT-1 PAIRS (col -1 = i+j==13) ===", flush=True)
w1_pairs = [(1,12), (2,11), (3,10), (4,9), (5,8), (6,7)]
for drop_name, dp, dho in [
    ("drop 2 w1 pairs (5,8),(6,7)", [(5,8),(6,7)], -2.0),
    ("drop 3 w1 pairs (4,9),(5,8),(6,7)", [(4,9),(5,8),(6,7)], -4.0),
    ("drop 4 w1 pairs (3..6)", [(3,10),(4,9),(5,8),(6,7)], -6.0),
    ("drop ALL 6 w1 pairs (depth=12!)", w1_pairs, -10.0),
]:
    for sh in (-6, -5, -4, -3, -2, -1, 0):
        eval_ho(f"{drop_name} sh={sh}", build_custom(drop_pairs=dp, shift=sh), dho)

print("\n=== TEST 3: DROP last_word PAIRS (5,7) / (5,6) / ALL last_word! ===", flush=True)
for drop_name, dp, cm, dho in [
    ("drop (5,7) [wt2]", [(5,7)], "exact4", -2.0),
    ("drop (5,7) + no_g", [(5,7)], "no_g", -4.0),
    ("drop (5,7) + only_y", [(5,7)], "only_y", -6.0),
    ("drop (5,7),(5,6) + only_y", [(5,7),(5,6)], "only_y", -18.0),
    ("drop (5,7),(5,6) + zero (NO last_word!)", [(5,7),(5,6)], "zero", -22.5),
    ("drop (5,7) + zero", [(5,7)], "zero", -12.0),
]:
    for sh in (-6, -5, -4, -3, -2, -1, 0, 1):
        eval_ho(f"{drop_name} sh={sh}", build_custom(drop_pairs=dp, cub_mode=cm, shift=sh), dho)

print("\n=== TEST 4: HIGHER PRECISION (depth=14 -> 32 rot check!) ===", flush=True)
for cl in (4, 5):
    for sh in (-4, -3, -2):
        eval_ho(f"spec(8,14,{cl},{sh},0)", spec(8, 14, cl, sh, 0), 0.0, check_32=True)
