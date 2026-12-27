"""
Test genuinely NEW input spans for paired GF(2^12) (x*y, x^2*y) (< 62 T?!):
  1. Check #47's minorcircuit_22187.json rank and structure.
  2. Sweep (common, singles, jet, swaps, skip_masks, tower_poly) in paired_field_tensor construction:
     - Varying A, B in F_8^* (7x7 = 49 twists per common place)
     - Varying skipped symmetric mask in F_8^* (7 choices per single place & jet)
     - Testing BOTH x_0^2*y_1 (jet at 0), x_3^2*y_2 (jet at inf), and quadratic degree-2 F_64 place!
  3. Test whether ANY choice drops rank below 62 (or active support below 62 via exact LP/nullity)!
"""
import zipfile, json, random

def gf_mul(a, b, k, poly):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> k: a ^= poly
    return r

def gf_pow(a, e, k, poly):
    r = 1
    while e:
        if e & 1: r = gf_mul(r, a, k, poly)
        e >>= 1; a = gf_mul(a, a, k, poly)
    return r

def mul8(a, b): return gf_mul(a, b, 3, 0xB)
def mul12(a, b): return gf_mul(a, b, 12, 0x1053)
def pow12(a, e): return gf_pow(a, e, 12, 0x1053)
def sq12(a): return mul12(a, a)

def gf2_inv_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next(k for k in range(i, n) if (rows[k] >> i) & 1)
        rows[i], rows[piv] = rows[piv], rows[i]
        for j in range(n):
            if j != i and ((rows[j] >> i) & 1): rows[j] ^= rows[i]
    return [r >> n for r in rows]

def apply_rows(rows, x):
    return sum((((r & x).bit_count() & 1) << i) for i, r in enumerate(rows))

def xor_list(xs):
    r = 0
    for v in xs: r ^= v
    return r

# Build F_8 embedding in GF(2^12)
r3 = next(z for z in range(2, 4096) if (pow12(z, 3) ^ z ^ 1) == 0)
emb3 = [pow12(r3, i) for i in range(3)]
for t in range(2, 4096):
    cols = [mul12(e, pow12(t, j)) for j in range(4) for e in emb3]
    try:
        enc8 = gf2_inv_cols(cols, 12); t8 = t; break
    except StopIteration: continue

# Pullback matrices for every F_8 place (0..7, None=inf) in plain and squared modes, plus deriv at 0!
def pull_place(pt, mode='plain'):
    # mode in ('plain', 'sq', 'deriv0', 'coeff3_sq', 'coeff2')
    pcols = []
    for bit in range(12):
        poly = apply_rows(enc8, 1 << bit)
        cs = [(poly >> (3 * j)) & 7 for j in range(4)]
        if mode == 'deriv0':
            val = cs[1]  # derivative at 0: cs[1] + cs[3]*p^2 = cs[1] at p=0
        elif mode == 'coeff3_sq':
            val = mul8(cs[3], cs[3])
        elif mode == 'coeff2':
            val = cs[2]
        else:
            if pt is None:
                val = cs[3]
            else:
                val = 0
                for j in range(4):
                    val ^= mul8(cs[j], gf_pow(pt, j, 3, 0xB))
            if mode == 'sq':
                val = mul8(val, val)
        pcols.append(val)
    return [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(3)]

# Target: (x*y, x^2*y) on GF(2^12)
rhs = [mul12(1 << i, 1 << j) | (mul12(sq12(1 << i), 1 << j) << 12) for i in range(12) for j in range(12)]
targets = [sum(((rhs[e] >> ob) & 1) << e for e in range(144)) for ob in range(24)]

def eval_pool(forms):
    # Return (spans, rank, active_count_after_greedy_nullspace)
    cols = []
    for u, v in forms:
        col = 0
        for i in range(12):
            if (u >> i) & 1: col |= v << (12 * i)
        cols.append(col)
    basis = {}; nullspace = []
    for idx, c in enumerate(cols):
        x = c; comb = 1 << idx
        while x:
            b = x.bit_length() - 1
            if b not in basis: basis[b] = (x, comb); break
            x ^= basis[b][0]; comb ^= basis[b][1]
        else: nullspace.append(comb)
    sols = []
    for t in targets:
        x = t; comb = 0
        while x:
            b = x.bit_length() - 1
            if b not in basis: return False, len(basis), 999
            x ^= basis[b][0]; comb ^= basis[b][1]
        sols.append(comb)
    # Count active support (since basis pivots are used directly, every basis pivot NOT in any sol is already dropped!)
    active = 0
    for sv in sols: active |= sv
    return True, len(basis), active.bit_count()

# Exact 7-term F_8 Wronskian pairs (u, v) and ALL F_8^* scalings (A, B)!
# Wait: scaling x -> A*x, y -> B*y maps (x*y, x^2*y) -> (AB xy, A^2 B x^2 y), which STILL spans (x*y, x^2*y)!!
def tr3(v): return v ^ mul8(v, v) ^ mul8(mul8(v, v), mul8(v, v))
def mask3(x): return sum((tr3(mul8(x, 1 << k)) & 1) << k for k in range(3))

# Also test ALL 7-term F_8 Wronskian decompositions from Bartoli-Zini-Zullo:
WRON8_BASE = [(1, 1), (2, 3), (3, 6), (4, 5), (5, 2), (6, 7), (7, 4)]

def twist_pair_f8(u, v, A, B):
    # pullback of linear forms u, v under x -> A*x, y -> B*y
    u2 = sum((((u & mul8(A, 1 << i)).bit_count() & 1) << i) for i in range(3))
    v2 = sum((((v & mul8(B, 1 << i)).bit_count() & 1) << i) for i in range(3))
    return u2, v2

# Precompute pullbacks for all 9 places
PL_PLAIN = {p: pull_place(p, 'plain') for p in list(range(8)) + [None]}
PL_SQ = {p: pull_place(p, 'sq') for p in list(range(8)) + [None]}
PL_D0 = pull_place(0, 'deriv0')
PL_C3SQ = pull_place(None, 'coeff3_sq')
PL_C2 = pull_place(None, 'coeff2')

def lift3(pr, m):
    return xor_list(pr[k] for k in range(3) if (m >> k) & 1)

# First check baseline (paired_field_tensor.py: 7 common + 2 singles + 1 jet at 0)
def build_f8_config(common, singles, swaps, skips, jet_mode='0'):
    forms = []
    for p in common:
        A, B = swaps.get(p, (1, 1))
        pr = PL_PLAIN[p]
        for u, v in WRON8_BASE:
            u2, v2 = twist_pair_f8(u, v, A, B)
            forms.append((lift3(pr, u2), lift3(pr, v2)))
    for idx, p in enumerate(singles):
        sk = skips[idx]
        pr_x = PL_SQ[p]; pr_y = PL_PLAIN[p]
        for m in range(1, 8):
            if m == sk: continue
            forms.append((lift3(pr_x, m), lift3(pr_y, m)))
    sk_j = skips[-1]
    if jet_mode == '0':
        pr_x = PL_SQ[0]; pr_y = PL_D0
    else:
        pr_x = PL_C3SQ; pr_y = PL_C2
    for m in range(1, 8):
        if m == sk_j: continue
        forms.append((lift3(pr_x, m), lift3(pr_y, m)))
    return forms

common0 = (0, 1, 2, 3, 4, 5, None)
singles0 = (6, 7)
sp, rk, act = eval_pool(build_f8_config(common0, singles0, {}, (7, 7, 7), '0'))
print(f"Baseline F_8 config (jet 0): spans={sp}, rank={rk}, active={act}")
sp2, rk2, act2 = eval_pool(build_f8_config(common0, singles0, {}, (7, 7, 7), 'inf'))
print(f"Baseline F_8 config (jet inf): spans={sp2}, rank={rk2}, active={act2}")

# Sweep 1,000 random (swaps, skips, common/singles split, jet_mode) to see if rank EVER drops below 62!
rng = random.Random(2026)
best_rk = rk; best_act = act; best_cfg = None
all_pts = list(range(8)) + [None]
for trial in range(1500):
    pts = list(all_pts); rng.shuffle(pts)
    com = tuple(pts[:7]); sng = tuple(pts[7:])
    sw = {p: (rng.randrange(1, 8), rng.randrange(1, 8)) for p in com}
    sk = tuple(rng.randrange(1, 8) for _ in range(3))
    jm = '0' if trial % 2 == 0 else 'inf'
    if jm == '0' and 0 not in com: continue
    fs = build_f8_config(com, sng, sw, sk, jm)
    sp, r, a = eval_pool(fs)
    if sp and (a < best_act or r < best_rk):
        best_rk = min(best_rk, r); best_act = min(best_act, a); best_cfg = (r, a, jm, com, sng, sk)
        print(f"  [trial {trial}] NEW BEST: rank={r}, active={a}, jet={jm}")
print(f"After 1,500 random F_8 twisted configs: best_rank={best_rk}, best_active={best_act}")

# NOW TEST SOMETHING RADICALLY NEW:
# What if instead of 2 single F_8 places (12) + 1 jet (6) = 18, we use ONE degree-2 F_64 place (15 ANDs!)
# + ONE single F_8 place? Wait: deg(x^2 y) = 9, 7 common F_8 places give deg 7 -> ONLY 3 F_8 degrees remain!
# A SINGLE degree-3 F_512 place? No, deg-3 over F_8 is F_{2^9} (29 ANDs > 18).
# A SINGLE degree-2 F_64 place (15 ANDs!) + 1 single F_8 place (6 ANDs) = 21 ANDs (> 18).
# Wait: what about 6 common F_8 places + 1 degree-2 F_64 place with WRON64_25 (25 ANDs!!)?
# Count: 6*7 + 25 = 67 (gives 8 degrees of (xy, x^2y)!), still need 2 degrees of x^2y = 1 deg-2 F_64 (15) -> 82.
# What about 5 common F_8 places + 1 deg-2 F_64 (WRON64_25) -> 7 deg of xy + 7 deg of x^2y: 5*7 + 25 = 60, + 3 F_8 singles (18) = 78.
# Check if rank of (all 9 F_8 places x ALL 7x7 twists = 441 forms) + jet is smaller? No, rank of subspace spanned by a place is 6 (or 7),
# Wait: WHY did baseline have rank = 62 (67 -> 62 = -5)? Let's check WHERE those 5 redundancies came from!
# Check rank of 7 common F_8 places alone!
com_only = build_f8_config(common0, (), {}, (7,), '0')[:-6]
_, rk_com, _ = eval_pool(com_only)
print(f"7 common F_8 places alone (49 forms): rank = {rk_com} (redundancies inside 7 common = {49 - rk_com})")
# Check 8 common F_8 places alone (56 forms)!
com8 = build_f8_config(tuple(all_pts[:8]), (), {}, (7,), '0')[:-6]
_, rk_com8, _ = eval_pool(com8)
print(f"8 common F_8 places alone (56 forms): rank = {rk_com8} (redundancies = {56 - rk_com8})")
# Check 9 common F_8 places alone (63 forms)!
com9 = build_f8_config(tuple(all_pts), (), {}, (7,), '0')[:-6]
_, rk_com9, _ = eval_pool(com9)
print(f"9 common F_8 places alone (63 forms): rank = {rk_com9} (redundancies = {63 - rk_com9})")
