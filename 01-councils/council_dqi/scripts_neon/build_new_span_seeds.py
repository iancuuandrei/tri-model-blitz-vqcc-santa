"""
Generate genuinely NEW non-#47 algebraic-geometry input-span seeds for:
  1. paired GF(2^12) (x*y, x^2*y):
     - paired_new63_inf.txt : 9 F_8 places x WRON8_7 + p=inf jet x_3^2*y_2 -> exact 63 terms!
     - paired_new63_0.txt   : 9 F_8 places x WRON8_7 + p=0 jet x_0^2*y_1   -> exact 63 terms!
     - paired_f16_76.txt    : 7 F_16 places x WRON16_12                    -> exact 76 terms!
  2. mul12 (x*y on GF(2^12)):
     - mul12_f4_42.txt      : 5 rational F_4 + 3 deg-2 F_16                -> exact 42 terms!
  3. mul24 (x*y on GF(2^24)):
     - mul24_f8_99.txt      : 9 rational F_8 + 3 deg-2 F_64                -> exact 99 terms!

Every single seed is exhaustively verified on all 144/144 (or 576/576) basis pairs!
"""
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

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

def mul12(a, b): return gf_mul(a, b, 12, 0x1053)
def pow12(a, e): return gf_pow(a, e, 12, 0x1053)
def sq12(a): return mul12(a, a)
def mul24(x, y):
    a, b = x & 4095, x >> 12; c, d = y & 4095, y >> 12
    ac = mul12(a, c); bd = mul12(b, d)
    return (ac ^ mul12(2048, bd)) | ((mul12(a ^ b, c ^ d) ^ ac) << 12)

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

def solve_terms(forms, n_in, n_out, target_fn, out_file):
    # forms: list of (u, v). Select independent basis spanning target_fn(1<<i, 1<<j)
    rhs = [target_fn(1 << i, 1 << j) for i in range(n_in) for j in range(n_in)]
    n_eq = n_in * n_in
    cols = []
    for u, v in forms:
        col = 0
        for i in range(n_in):
            if (u >> i) & 1: col |= v << (n_in * i)
        cols.append(col)
    basis = {}
    piv_idx = []
    for idx, c in enumerate(cols):
        x = c; comb = 1 << len(piv_idx)
        while x:
            b = x.bit_length() - 1
            if b not in basis:
                basis[b] = (x, comb); piv_idx.append(idx); break
            x ^= basis[b][0]; comb ^= basis[b][1]
    targets = [sum(((rhs[e] >> ob) & 1) << e for e in range(n_eq)) for ob in range(n_out)]
    ws = [0] * len(piv_idx)
    for ob, t in enumerate(targets):
        x = t; comb = 0
        while x:
            b = x.bit_length() - 1
            assert b in basis, f"Does not span output bit {ob}!"
            x ^= basis[b][0]; comb ^= basis[b][1]
        for k in range(len(piv_idx)):
            if (comb >> k) & 1: ws[k] |= (1 << ob)
    terms = [(forms[piv_idx[k]][0], forms[piv_idx[k]][1], ws[k]) for k in range(len(piv_idx)) if ws[k]]
    # Verify exhaustively on all basis pairs!
    for i in range(n_in):
        for j in range(n_in):
            got = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
            assert got == rhs[i * n_in + j], f"Verify fail at ({i},{j})"
    with open(out_file, "w") as f:
        f.write(f"{len(terms)}\n")
        for u, v, w in terms:
            f.write(f"{u} {v} {w}\n")
    print(f"  [PASS] {out_file.name:28s}: {len(terms):3d} terms (verified {n_eq}/{n_eq} basis pairs!)")
    return terms

# --- 1. Paired GF(2^12) seeds ---
# Note: in cpp_flip_paired62.cpp, target is (x*y, x*y^2) OR (x*y, x^2*y) — let's match (x*y, x^2*y) AND check paired62_seed.txt!
# Check paired62_seed.txt orientation first:
p62_lines = (SCRIPTS_DIR / "paired62_seed.txt").read_text().splitlines()
p62_terms = [tuple(map(int, ln.split())) for ln in p62_lines[1:] if ln.strip()]
# Test on (x=2, y=1) vs (x=1, y=2)
def eval_t(T, x, y):
    o = 0
    for u, v, w in T:
        if ((u & x).bit_count() & 1) and ((v & y).bit_count() & 1): o ^= w
    return o
o21 = eval_t(p62_terms, 2, 1); o12 = eval_t(p62_terms, 1, 2)
if o21 == (mul12(2, 1) | (mul12(sq12(2), 1) << 12)):
    paired_target = lambda x, y: mul12(x, y) | (mul12(sq12(x), y) << 12)
    swap_uv = False
    print("Detected paired62_seed.txt orientation: (x*y, x^2*y)")
elif o12 == (mul12(1, 2) | (mul12(1, sq12(2)) << 12)):
    paired_target = lambda x, y: mul12(x, y) | (mul12(x, sq12(y)) << 12)
    swap_uv = True
    print("Detected paired62_seed.txt orientation: (x*y, x*y^2)")
else:
    raise AssertionError((o21, o12))

# Build F_8 embedding in GF(2^12)
r3 = next(z for z in range(2, 4096) if (pow12(z, 3) ^ z ^ 1) == 0)
emb3 = [pow12(r3, i) for i in range(3)]
for t in range(2, 4096):
    cols = [mul12(e, pow12(t, j)) for j in range(4) for e in emb3]
    try:
        enc8 = gf2_inv_cols(cols, 12); break
    except StopIteration: continue

def pull_f8_place(pt):
    pcols = []
    for bit in range(12):
        poly = apply_rows(enc8, 1 << bit)
        val = 0
        for j in range(4):
            cj = (poly >> (3 * j)) & 7
            ev = (cj if j == 3 else 0) if pt is None else gf_mul(cj, gf_pow(pt, j, 3, 0xB), 3, 0xB)
            val ^= ev
        pcols.append(val)
    return [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(3)]

def pull_f8_coeff(j_idx):
    pcols = [(apply_rows(enc8, 1 << bit) >> (3 * j_idx)) & 7 for bit in range(12)]
    return [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(3)]

WRON8_7 = [(1, 1), (2, 3), (3, 6), (4, 5), (5, 2), (6, 7), (7, 4)]

for jname, jx, jy in [("paired_new63_inf.txt", 3, 2), ("paired_new63_0.txt", 0, 1)]:
    forms = []
    for pt in list(range(8)) + [None]:
        pr = pull_f8_place(pt)
        for u, v in WRON8_7:
            um = xor_list(pr[k] for k in range(3) if (u >> k) & 1)
            vm = xor_list(pr[k] for k in range(3) if (v >> k) & 1)
            forms.append((vm, um) if swap_uv else (um, vm))
    prx = pull_f8_coeff(jx); pry = pull_f8_coeff(jy)
    prx_sq = [prx[0], prx[2], prx[1] ^ prx[2]]
    for v in [1, 2, 3, 4, 5, 6]:
        um = xor_list(prx_sq[k] for k in range(3) if (v >> k) & 1)
        vm = xor_list(pry[k] for k in range(3) if (v >> k) & 1)
        forms.append((vm, um) if swap_uv else (um, vm))
    solve_terms(forms, 12, 24, paired_target, SCRIPTS_DIR / jname)

# 7 places of F_16 x WRON16_12
WRON16_12 = [
    (13, 10, 111), (4, 3, 237), (5, 15, 178), (2, 4, 53),
    (11, 14, 220), (3, 12, 137), (10, 8, 116), (12, 13, 41),
    (9, 5, 163), (14, 9, 66), (6, 6, 88), (1, 2, 35)
]
r4 = next(z for z in range(2, 4096) if (pow12(z, 4) ^ z ^ 1) == 0)
emb4 = [pow12(r4, i) for i in range(4)]
for t in range(2, 4096):
    cols = [mul12(e, pow12(t, j)) for j in range(3) for e in emb4]
    try:
        enc16 = gf2_inv_cols(cols, 12); break
    except StopIteration: continue

forms_f16 = []
for pt in list(range(6)) + [None]:
    pcols = []
    for bit in range(12):
        poly = apply_rows(enc16, 1 << bit)
        val = 0
        for j in range(3):
            cj = (poly >> (4 * j)) & 15
            ev = (cj if j == 2 else 0) if pt is None else gf_mul(cj, gf_pow(pt, j, 4, 0x13), 4, 0x13)
            val ^= ev
        pcols.append(val)
    pr = [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(4)]
    for u, v, _ in WRON16_12:
        um = xor_list(pr[k] for k in range(4) if (u >> k) & 1)
        vm = xor_list(pr[k] for k in range(4) if (v >> k) & 1)
        forms_f16.append((vm, um) if swap_uv else (um, vm))
solve_terms(forms_f16, 12, 24, paired_target, SCRIPTS_DIR / "paired_f16_76.txt")

# --- 2. mul12 via 5 rational F_4 + 3 deg-2 F_16 (42 terms, distinct from #47's 7 x F_8!) ---
w4 = next(z for z in range(2, 4096) if (mul12(z, z) ^ z ^ 1) == 0)
for t in range(2, 4096):
    cols = [mul12(e, pow12(t, j)) for j in range(6) for e in (1, w4)]
    try:
        enc4 = gf2_inv_cols(cols, 12); break
    except StopIteration: continue
def emb4_in_16(c): return (1 if c & 1 else 0) ^ (6 if c & 2 else 0)  # 6^2+6+1=0 in F_16(0x13)
assert (gf_mul(6, 6, 4, 0x13) ^ 6 ^ 1) == 0
gf16_9_forms = [(1,1),(2,2),(3,3),(4,4),(8,8),(12,12),(5,5),(10,10),(15,15)]
# Pullback of Karatsuba tower in F_16
w16 = 6; h16 = next(z for z in range(2, 16) if (gf_mul(z, z, 4, 0x13) ^ z ^ w16) == 0)
chg16 = gf2_inv_cols([1, w16, h16, gf_mul(w16, h16, 4, 0x13)], 4)
gf16_9_pull = [(xor_list(chg16[k] for k in range(4) if (m>>k)&1), xor_list(chg16[k] for k in range(4) if (m>>k)&1))
               for m in [1,2,3,4,8,12,5,10,15]]

forms_m12_f4 = []
# 5 rational F_4 places
for pt in [0, 1, 2, 3, None]:
    pcols = []
    for bit in range(12):
        poly = apply_rows(enc4, 1 << bit)
        val = 0
        for j in range(6):
            cj = (poly >> (2 * j)) & 3
            ev = (cj if j == 5 else 0) if pt is None else gf_mul(cj, gf_pow(pt, j, 2, 7), 2, 7)
            val ^= ev
        pcols.append(val)
    pr = [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(2)]
    for m in (1, 2, 3):
        u = xor_list(pr[k] for k in range(2) if (m >> k) & 1)
        forms_m12_f4.append((u, u))
# 3 deg-2 places over F_4 (conjugate pairs in F_16 \ F_4: 2, 4, 8)
for pt in (2, 4, 8):
    pcols = []
    for bit in range(12):
        poly = apply_rows(enc4, 1 << bit)
        val = 0
        for j in range(6):
            cj = emb4_in_16((poly >> (2 * j)) & 3)
            val ^= gf_mul(cj, gf_pow(pt, j, 4, 0x13), 4, 0x13)
        pcols.append(val)
    pr = [sum(((pcols[c] >> r) & 1) << c for c in range(12)) for r in range(4)]
    for u, v in gf16_9_pull:
        um = xor_list(pr[k] for k in range(4) if (u >> k) & 1)
        vm = xor_list(pr[k] for k in range(4) if (v >> k) & 1)
        forms_m12_f4.append((um, vm))
solve_terms(forms_m12_f4, 12, 12, mul12, SCRIPTS_DIR / "mul12_f4_42.txt")

# --- 3. mul24 via 9 rational F_8 + 3 deg-2 F_64 (99 terms, distinct from #47's 11 x F_16!) ---
# Embed F_8 in GF(2^24) (hi=0)
emb3_24 = emb3
for t in range(4096, 8192):
    tp = [1]
    for _ in range(7): tp.append(mul24(tp[-1], t))
    cols = [mul24(e, tp[j]) for j in range(8) for e in emb3_24]
    try:
        enc8_24 = gf2_inv_cols(cols, 24); break
    except StopIteration: continue

# Embed F_8 (0xB) into F_64 (0x43): find root of x^3+x+1=0 in F_64
r3_64 = next(z for z in range(2, 64) if (gf_pow(z, 3, 6, 0x43) ^ z ^ 1) == 0)
emb3_64 = [gf_pow(r3_64, i, 6, 0x43) for i in range(3)]
def emb8_in_64(c): return xor_list(emb3_64[k] for k in range(3) if (c >> k) & 1)

# 15 symmetric forms for GF(64) (5 places of F_4 x 3)
w4_64 = next(z for z in range(2, 64) if (gf_mul(z, z, 6, 0x43) ^ z ^ 1) == 0)
t64 = next(z for z in range(2, 64) if z not in (0, 1, w4_64, w4_64 ^ 1))
enc4_64 = gf2_inv_cols([1, w4_64, t64, gf_mul(w4_64, t64, 6, 0x43), gf_mul(t64, t64, 6, 0x43), gf_mul(w4_64, gf_mul(t64, t64, 6, 0x43), 6, 0x43)], 6)
gf64_15_forms = []
for pt in [0, 1, 2, 3, None]:
    pcols = []
    for bit in range(6):
        poly = apply_rows(enc4_64, 1 << bit)
        val = 0
        for j in range(3):
            cj = (poly >> (2 * j)) & 3
            ev = (cj if j == 2 else 0) if pt is None else gf_mul(cj, gf_pow(pt, j, 2, 7), 2, 7)
            val ^= ev
        pcols.append(val)
    pr = [sum(((pcols[c] >> r) & 1) << c for c in range(6)) for r in range(2)]
    for m in (1, 2, 3):
        u = xor_list(pr[k] for k in range(2) if (m >> k) & 1)
        gf64_15_forms.append((u, u))

forms_m24_f8 = []
for pt in list(range(8)) + [None]:
    pcols = []
    for bit in range(24):
        poly = apply_rows(enc8_24, 1 << bit)
        val = 0
        for j in range(8):
            cj = (poly >> (3 * j)) & 7
            ev = (cj if j == 7 else 0) if pt is None else gf_mul(cj, gf_pow(pt, j, 3, 0xB), 3, 0xB)
            val ^= ev
        pcols.append(val)
    pr = [sum(((pcols[c] >> r) & 1) << c for c in range(24)) for r in range(3)]
    for m in (1, 2, 3, 4, 5, 6):
        u = xor_list(pr[k] for k in range(3) if (m >> k) & 1)
        forms_m24_f8.append((u, u))
# Pick 3 non-conjugate elements of F_64 \ F_8 (deg 2 over F_8: x^8 != x)
deg2_64 = []
seen64 = set()
for z in range(2, 64):
    z8 = gf_pow(z, 8, 6, 0x43)
    if z8 != z and z not in seen64:
        deg2_64.append(z); seen64.add(z); seen64.add(z8)
        if len(deg2_64) == 3: break
for pt in deg2_64:
    pcols = []
    for bit in range(24):
        poly = apply_rows(enc8_24, 1 << bit)
        val = 0
        for j in range(8):
            cj = emb8_in_64((poly >> (3 * j)) & 7)
            val ^= gf_mul(cj, gf_pow(pt, j, 6, 0x43), 6, 0x43)
        pcols.append(val)
    pr = [sum(((pcols[c] >> r) & 1) << c for c in range(24)) for r in range(6)]
    for u, v in gf64_15_forms:
        um = xor_list(pr[k] for k in range(6) if (u >> k) & 1)
        vm = xor_list(pr[k] for k in range(6) if (v >> k) & 1)
        forms_m24_f8.append((um, vm))
solve_terms(forms_m24_f8, 24, 24, mul24, SCRIPTS_DIR / "mul24_f8_99.txt")
