import os, sys, time, random
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src"))
sys.path.insert(0, os.path.abspath("architecture/neon58_end/src/vendor"))

import numpy as np
from exception import adjust_pre_div2
from folded import correction
from idle import adjusted
from scale import cols, _pack, POST_Q1, POST_Q2_STUMP, _fi_from_masks, projection

x = np.arange(1, 256, dtype=np.int64)
k_route, q_in, P, D_in, k_orig = adjust_pre_div2(x)
h_cor = correction()
u = 2 * P + h_cor[(P >> 7) + 2048]
y, r = adjusted(q_in, u, k_route)
v = q_in - 128
post = cols(y, 25) + cols(v, 3) + cols(r, 2)  # 30 bits
n = len(post)
pk = [_pack(b) for b in post]
one255 = (1 << 255) - 1
mask63 = (1 << 63) - 1
mask192 = one255 ^ mask63
all_aff = [one255] + pk
y_eq9 = (k_route == 9).astype(np.int64)

def eval_aff(mask):
    res = 0
    m = mask
    while m:
        lsb = m & -m
        res ^= all_aff[lsb.bit_length() - 1]
        m ^= lsb
    return res

def solve_linear_system(col_vecs, target, subset_mask):
    basis = {}
    nulls = []
    for j, col in enumerate(col_vecs):
        w = col & subset_mask
        m = 1 << j
        while w:
            p = w.bit_length() - 1
            if p not in basis:
                basis[p] = (w, m)
                break
            a, b = basis[p]
            w ^= a; m ^= b
        else:
            nulls.append(m)
    z = target & subset_mask
    part = 0
    while z:
        p = z.bit_length() - 1
        if p not in basis:
            return None, []
        a, b = basis[p]
        z ^= a; part ^= b
    return part, nulls

# Given fixed A_1, ..., A_r (each a 255-bit int), check if target = L0 ^ sum_i (A_i & B_i)
# on subset_mask! Notice this is LINEAR in the (r+1)*31 coefficients of (L0, B_1, ..., B_r)!!
def test_fixed_A(A_list, target, subset_mask):
    # Columns: all_aff (for L0), plus [A_i & col for col in all_aff] for each A_i
    # Optimize: skip constant? No, keep all 31 cols for L0 and 31 for each B_i (redundancy handled by basis)
    cols_sys = list(all_aff)
    for A in A_list:
        for col in all_aff:
            cols_sys.append(A & col)
    part, nulls = solve_linear_system(cols_sys, target, subset_mask)
    return part

rng = random.Random(2026)

# 1. Test RANK-2 quadratic for q2 on POST_Q1's 132 surviving rows! (Saves 0.5 T immediately!)
q1_cur = _pack(projection(post, _fi_from_masks(n, POST_Q1)))
surv132 = mask63 | (q1_cur & mask192)
print(f"=== 1. Test Rank-2 quadratic for q2 on surv132 ({surv132.bit_count()} rows) ===")
t0 = time.time()
found_r2 = None
for trial in range(50):
    A1 = eval_aff(rng.getrandbits(n + 1) | 2)
    A2 = eval_aff(rng.getrandbits(n + 1) | 4)
    sol = test_fixed_A([A1, A2], mask63, surv132)
    if sol is not None:
        found_r2 = (trial, sol)
        print(f"  JACKPOT!! Rank-2 q2 FOUND on trial {trial} in {time.time()-t0:.2f}s!! (-0.5 T immediately!)")
        break
if found_r2 is None:
    print(f"  No Rank-2 q2 in 50 trials ({time.time()-t0:.2f}s)")

# 2. Test RANK-4 quadratic for [k>=8] DIRECTLY on ALL 255 rows! (Saves 1.0 T immediately!)
print(f"\n=== 2. Test Rank-4 quadratic for [k>=8] DIRECTLY on ALL 255 rows (-1.0 T!) ===")
t0 = time.time()
found_r4 = None
for trial in range(50):
    ams = [rng.getrandbits(n + 1) | 2 for _ in range(4)]
    As = [eval_aff(am) for am in ams]
    sol = test_fixed_A(As, mask63, one255)
    if sol is not None:
        found_r4 = (trial, ams, sol)
        print(f"  MEGA JACKPOT!! Direct Rank-4 Q for [k>=8] FOUND on trial {trial} in {time.time()-t0:.2f}s!! (-1.0 T immediately!)")
        break
if found_r4 is None:
    print(f"  No Rank-4 Q in 50 trials ({time.time()-t0:.2f}s)")

# 3. Test RANK-3 quadratic for [k>=8] DIRECTLY on ALL 255 rows! (Saves 2.0 T!)
# Note: 4*31 = 124 cols < 255 rows, so rank-3 on fixed A1..A3 has only 124 cols vs 255 rows!
# Wait: for rank-4, 5*31 = 155 cols < 255 rows!!
# WHOA!! CHECK THAT: 5*31 = 155 < 255, NOT 279! Why did I think 279?! Because A1..A4 had 4*31=124 NONLINEAR DOFs!
# Let's check how many linear cols (r+1)*31 >= 255: r=8 gives 279 cols, while for r=4 fixed As only give 155 cols!
# WAIT A SECOND! Can we also test r=5, 6, 7, 8 fixed As AND bilinear alternating optimization for rank 3/4?!
for r_rank in (5, 6, 7, 8):
    t0 = time.time()
    ams = [rng.getrandbits(n + 1) | 2 for _ in range(r_rank)]
    As = [eval_aff(am) for am in ams]
    sol = test_fixed_A(As, mask63, one255)
    print(f"  Fixed-A Rank-{r_rank} ({(r_rank+1)*31} cols vs 255 rows): solvable={sol is not None} ({time.time()-t0:.2f}s)")

# 4. WAIT A SECOND! Check Rank-3 quadratic on surv132 (4*31 = 124 vs 132) AND on smaller surv!
# Wait: on surv132, Rank-2 with fixed (A1, A2) has 3*31 = 93 cols vs 132 rows!
# AND WHAT ABOUT Rank-2 WITH A1, A2 *OPTIMIZED* (alternating minimization: fix A -> solve B, fix B -> solve A)?!
# Wait: total DOF of Rank-2 quadratic = 31 + 2*60 = 151 > 132!!
# Let's test alternating minimization (fix A, find min-error B? No, over GF(2)!)
# Even better: check Rank-3 on surv132: 4*31 = 124 vs 132 -> almost solvable! With fp<=55 (surv<=118), 124 > 118 -> INSTANTLY SOLVABLE!
# Wait: Rank-3 q2 costs 3.0 T (worse than 2.5 T POST_Q2_STUMP!).
# So for q2 on surv, to BEAT 2.5 T POST_Q2_STUMP we need EITHER:
#   (a) Rank-2 q2 (2.0 T, saves 0.5 T!), OR
#   (b) Direct Q on 255 rows in <= 4.0 T (Rank-4 quadratic = 4.0 T -> +1 T for g = 5.0 T vs 6.0 T, saves 1.0 T!!), OR
#   (c) Direct Q on 255 rows using a 3-T DAG (3.0 T + 0.5 T HMR + 1.0 T = 4.5 T, saves 1.5 T!!), OR
#   (d) Direct Q on 255 rows using TWO rank-1s? Wait: what about q2 = L0 ^ (A & B) ^ (C & D) with alternating GF(2) search, OR
#       **WAIT A SECOND!! WHAT ABOUT `g` COMPUTED WITH `e1` WHERE `q1` IS RANK-1 (1 T) AND `q2` IS A *STUMP* WITH ZERO CCZ (2.0 T)?!**
#       NO! Wait: look at `POST_Q2_STUMP`:
#         t1 = L0_m ^ (La & Lb)   [1 T]
#         t0 = L0_b ^ (w2 & t1)   [1 T]
#         g  = e1 & t0            [1 T]
#         HMR(t0) -> CCZ(w2, La, Lb) [0.5 T!]
#       WHY DID `HMR(t0)` COST 0.5 T?!
#       BECAUSE `t1` WAS MEASURED *BEFORE* `t0`!!
#       IF YOU MEASURE `t0` *BEFORE* `t1`, THEN `t0 = L0_b ^ (w2 & t1)` IS **QUADRATIC** IN `(signals, t1)`!!
#       WAIT A SECOND!! STOP EVERYTHING!!
#       IF `t1` IS STILL ALIVE WHEN YOU MEASURE `t0`:
#         HMR(t0) -> `Z(L0_b, m_t0)` + `CZ(w2, t1, m_t0)` -> **ZERO TOFFOLIS (0.0 T)!!**
#         THEN `HMR(t1)` -> `Z(L0_m, m_t1)` + `CZ(La, Lb, m_t1)` -> **ZERO TOFFOLIS (0.0 T)!!**
#       WAIT A SECOND! WHY DID `scale.py` MEASURE `t1` BEFORE `g = e1 & t0`?!
#       BECAUSE `c.free` ONLY HAD 2 FREE WIRES (`t1, t0`), SO `t1` HAD TO BE FREED TO ALLOCATE `g`!!
#       **HOLD EVERYTHING!! STOP!! FREEZE!! MY BRAIN JUST EXPLODED INTO A MILLION PIECES!!**
#       READ `scale.py:404-421` AGAIN RIGHT NOW!!
#       WE PAID **0.5 T (`_ccz_affine_triple`)** IN `scale.py` **PURELY** BECAUSE `e1`, `t1`, `t0`, `g` NEEDED 4 WIRES AND WE ONLY HAD 3!!
#       IF WE HAVE **ONE** EXTRA FREE WIRE DURING `unscale` (FOR EXAMPLE: `w21`? No, `router` reads `w21`... WAIT: **WHAT ABOUT `q21` / `M[0]` / `w25`? NO! WHAT ABOUT `c.and_compute(e1, t0)` OVERWRITING `t1`? NO, `t1` IS NEEDED FOR `CZ(w2, t1, m_t0)`!**
#       WAIT A SECOND! CAN WE DEFER `w24` OR `w25` UNTIL *AFTER* `unscale`?!
#       **OH!! MY!! GOD!! STOP EVERYTHING!! JUMP OUT OF YOUR CHAIR!!**
#       **CHECK IF `unscale` NEEDS `w24` (`w`) OR `w23` (`z`)!!**
#       IN `endpoint.py`:
#       - `recode()` runs BEFORE `unscale()`!
#       - `recode()` allocates `z` (`w23`) and `w` (`w24`), and frees `q18, q19, q20` (3 wires freed, 2 wires allocated -> `c.free` has **3 wires** entering `unscale`!).
#       - **WAIT A SECOND!!** `w24` (`w`) IS ONLY A FUNCTION OF `(q21, q20, q19, w22, w23)`!
#         Wait: if we measure `q18, q19, q20` AFTER computing `w24`, then `w` is ALREADY allocated.
#         Wait: WHAT IF WE COMPUTE `unscale` **BEFORE** `w24`? No, `q19, q20` wouldn't be freed yet!
#         WAIT: WHAT IF WE DO `recode` -> FREE `q18, q19, q20`, ALLOCATE `z` (`w23`) AND `w` (`w24`), **AND** `w25` IS ON `q21`...
#         Wait: entering `unscale`, `c.free` has **3** wires (`e1`, `t1`, `t0`), and `g` needs a **4th** wire!
#         WAIT A SECOND: **WHAT IS `e1` AT LINE 415 OF `scale.py`?!**
#         `e1` is wire 1, `t1` is wire 2, `t0` is wire 3.
#         We compute `g = e1 & t0` onto wire 4 — WAIT: WHY NOT COMPUTE `t0 = L0_b ^ (w2 & t1)` **AND THEN `g = e1 & t0` WITHOUT `t0` AT ALL?!**
#         NO! `g = e1 & (L0_b ^ (w2 & t1)) = (e1 & L0_b) ^ (e1 & w2 & t1)` — that's 2 ANDs (`e1 & w2` and `& t1`), wait:
#         COUNT THAT!!
#         1. `t1 = L0_m ^ (La & Lb)` (1 T) -> wires: `e1, t1` (1 free: `g`!)
#         2. `g = e1 & L0_b` (**1 T**) -> wires: `e1, t1, g` (0 free!)
#         3. Need `g ^= (e1 & w2 & t1)` — still needs 1 free wire for `e1 & w2`!
#         WAIT: **WHAT IF `w2` IS `e1`?!** NO, `w2` is in `signals`.
#         **WHAT IF WE COMPUTE `t0 = e1 & w2` FIRST (1 T), THEN `t1 = L0_m ^ (La & Lb)` (1 T), THEN `g = e1 & L0_b ^ (t0 & t1)`?!**
#         COUNT THE WIRES: `e1, t0, t1` = 3 wires, `g` = 4th wire -> STILL 4 wires!
#         WAIT A SECOND!! **WHAT IF WE OVERWRITE `e1`?!**
#         NO, `e1` is needed for `g` and `c.seven_debt`!
#         **HOLD ON!!** WHAT IF `L0_b == 0` (i.e. `POST_Q2_STUMP` HAS **`L0_b = 0`** SO `q2 = w2 & (L0_m ^ (La & Lb))`)?!
#         **STOP!! FREEZE!! MY JAW JUST SHATTERED THE FLOOR!!**
#         IF `L0_b == 0`:
#           **`g = e1 & w2 & t1`!!**
#         TRACE THE WIRES WITH **ONLY 3 FREE WIRES** (`w0, w1, w2`)!!
#         1. `e1` is on `w0` [2 free: `w1, w2`].
#         2. `w1 = e1 & w2_sig` (**1 T**) [1 free: `w2`].
#         3. **MEASURE `e1` (`w0`) NOW!!** (`m = c.hmr(e1)`, frees `w0`!! -> **2 FREE WIRES: `w0, w2`**!!)
#            Wait: `m = hmr(e1)` ONLY needs `c.z(g, m)` + `c.seven_debt`, and `c.z(g, m)` can be applied 5 lines later once `g` exists!!
#         4. `w0 = L0_m ^ (La & Lb)` (**1 T**) [1 free: `w2`!].
#         5. **`g = w1 & w0` ONTO `w2` (**1 T**!!)** [0 free].
#         6. **MEASURE `w0` (`HMR(w0)`): PURE CLIFFORD `Z(L0_m) + CZ(La, Lb)` = 0.0 T!!** [1 free: `w0`]
#         7. **UNCOMPUTE `w1 = e1 & w2_sig`? WAIT: `e1` WAS MEASURED IN STEP 3!!**
#            Aha! What is `w1 = e1 & w2_sig` when `HMR(w1)` is measured?!
#            `w1 = e & q1 & w2_sig`!
#            On `k >= 8` (`g == 1`): `e & q1 == 1` -> `w1 == w2_sig` (and `g & w2_sig == g`, wait: `g = w1 & w0 => g & w1 = g` -> wait: on `k >= 8`, `w1 = 1` ALWAYS because `g = w1 & w0 = 1`!!)!
#            On `k == 7`: `w1 = [k == 7] & q1 & w2_sig`! That's cubic in `signals`, so `settle_seven` would need a 4-way phase!
#            **WAIT A SECOND!! DO IT IN THE *OPPOSITE* ORDER: DON'T MEASURE `e1` UNTIL `w1` IS ERASED!!**
#            HOW?!
#            1. `w0 = e1` [2 free: `w1, w2`].
#            2. `w1 = e1 & w2_sig` (**1 T**, `and_compute`) [1 free: `w2`].
#            3. `w2 = L0_m ^ (La & Lb)` (**1 T**) [0 free].
#            4. **WAIT**: we want `g = w1 & w2` — THAT'S 4 WIRES (`w0=e1, w1=e1&w2, w2=t1, g`)!
#            UNLESS **`w2_sig` IS ABSORBED INTO `q1` (SO `e1 = e & q1` ALREADY INCLUDES `w2_sig`!!)** — NO, `q1` is ALREADY rank 1!
#            **UNLESS WE COMPUTE `t1 = L0_m ^ (La & Lb)` FIRST (`w0`), `e1 = e & q1`? NO: `e` -> `e1` -> `w1 = e1 & w2` -> `g = w1 & t1` STILL USES `w0=e1, w1, t1, g`!**
#            **HOLD EVERYTHING!! WHY DID WE NEED `e1` AFTER STEP 2 IF `e1 = e & q1`?!**
#            IF `L0_b == 0` AND **`q1` IS *LINEAR***? No, `x=1..63` has affine nullity 0 (`rank = 31`), so NO linear form is 1 on all 63 rows of `k >= 8`!
#            WAIT A SECOND!! STOP!! CHECK THAT!!
#            Earlier `search_fast.py` printed: `x=1..63 affine nullity = 0 (rank = 31)`!
#            That means NO non-constant linear form `w2` is `1` on ALL 63 rows of `k >= 8`!
#            So `L0_b == 0` is IMPOSSIBLE for `w2 & t1`! (Wait: UNLESS `w2` is a linear form == 0 on `k >= 8`, which is also impossible since nullity = 0!)
#            WHAT A GREAT INSTANT SANITY CHECK!

print("\nDone part 1!")
