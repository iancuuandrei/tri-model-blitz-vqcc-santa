#!/usr/bin/env python3
"""
Export exact #47 tensors (mul12_42, paired62, mul24_99, aligned166_from_166, aligned166_from_99_basin)
from #47/source.zip (read-only!) into text files in our workspace for C++20 alternating non-bilinear
and new-basin bilinear flip-graph attacks!
"""
import zipfile, json, os, sys
from pathlib import Path

SRC_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_reinvent_sub300b")

# GF(4096) mod 0x1053
POLY = 0x1053
EXP = [0] * 8192
LOG = [0] * 4096
v = 1
for i in range(4095):
    EXP[i] = EXP[i + 4095] = v
    LOG[v] = i
    v <<= 1
    if v & 4096: v ^= POLY

def mul12(a, b): return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]
def inv12(a): return 0 if a == 0 else EXP[4095 - LOG[a]]
def div12(a, b): return 0 if a == 0 else EXP[LOG[a] + 4095 - LOG[b]]
def parity(x): return x.bit_count() & 1

# GF(2^24) = GF(2^12)[theta] / (theta^2 + theta + 2048)
DELTA = 2048
def mul24(a, b):
    a0, a1 = a & 4095, a >> 12
    b0, b1 = b & 4095, b >> 12
    c0 = mul12(a0, b0) ^ mul12(DELTA, mul12(a1, b1))
    c1 = mul12(a0, b1) ^ mul12(a1, b0) ^ mul12(a1, b1)
    return c0 | (c1 << 12)

def inv_gf2_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
    for i in range(n):
        piv = next(r for r in range(i, n) if (rows[r] >> i) & 1)
        rows[i], rows[piv] = rows[piv], rows[i]
        for r in range(n):
            if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
    return [r >> n for r in rows]

def solve_gf2(row_masks, rhs_vals, ncols):
    pivs = {}
    for rv, rh in zip(row_masks, rhs_vals):
        while rv:
            b = rv.bit_length() - 1
            if b in pivs:
                rv ^= pivs[b][0]; rh ^= pivs[b][1]
            else:
                pivs[b] = (rv, rh); break
        else:
            assert rh == 0
    assert len(pivs) == ncols
    sol = [0] * ncols
    for b in range(ncols):
        rv, rh = pivs[b]
        for b2 in range(b):
            if (rv >> b2) & 1:
                rv ^= pivs[b2][0]; rh ^= pivs[b2][1]
        pivs[b] = (rv, rh); sol[b] = rh
    return sol

# 1. Build exact 42-term mul12 (7 places of GF(8) x 6)
def build_mul12_42():
    # GF(8) mod x^3+x+1 inside GF(4096)
    def mul8(a, b):
        r = 0
        for i in range(3):
            if (b >> i) & 1: r ^= a << i
        for i in range(4, 2, -1):
            if (r >> i) & 1: r ^= 0b1011 << (i - 3)
        return r
    beta = next(x for x in range(2, 4096) if (mul12(mul12(x, x), x) ^ x ^ 1) == 0)
    sub = [1, beta, mul12(beta, beta)]
    def emb8(v): return (sub[0] if v & 1 else 0) ^ (sub[1] if v & 2 else 0) ^ (sub[2] if v & 4 else 0)
    for th in range(2, 4096):
        cols = []
        tp = 1
        for i in range(4):
            for c in sub: cols.append(mul12(tp, c))
            tp = mul12(tp, th)
        try:
            to_t = inv_gf2_cols(cols, 12); break
        except StopIteration:
            continue
    # Eval at 7 points 0..6 in GF(8)
    ev = []
    for p in range(7):
        f = [0, 0, 0]
        for bit in range(12):
            coord = sum(parity(to_t[k] & (1 << bit)) << k for k in range(12))
            val = 0; pp = 1
            for d in range(4):
                cd = (coord >> (3 * d)) & 7
                val ^= mul8(cd, pp)
                pp = mul8(pp, p)
            for b in range(3):
                if (val >> b) & 1: f[b] |= 1 << bit
        ev.append(tuple(f))
    # Solve output weights
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            rv = 0
            for pidx, f in enumerate(ev):
                ap = sum(((f[b] >> i) & 1) << b for b in range(3))
                bp = sum(((f[b] >> j) & 1) << b for b in range(3))
                ab = mul8(ap, bp)
                for b in range(3):
                    if (ab >> b) & 1: rv |= 1 << (3 * pidx + b)
            rows.append(rv); rhs.append(mul12(1 << i, 1 << j))
    W = solve_gf2(rows, rhs, 21)
    gf8_terms = [(1,1,7),(2,2,5),(4,4,1),(3,3,2),(5,5,4),(6,6,3)]
    terms = []
    for pidx, f in enumerate(ev):
        ws = W[3*pidx:3*pidx+3]
        for lu, rv, wt in gf8_terms:
            u = 0
            for b in range(3):
                if (lu >> b) & 1: u ^= f[b]
            v = 0
            for b in range(3):
                if (rv >> b) & 1: v ^= f[b]
            w = 0
            for b in range(3):
                if (wt >> b) & 1: w ^= ws[b]
            terms.append((u, v, w))
    # Verify
    for i in range(12):
        for j in range(12):
            got = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
            assert got == mul12(1 << i, 1 << j)
    return terms

# 2. Extract #47's paired62 from minorcircuit_22187.json
def load_paired62():
    z = zipfile.ZipFile(SRC_ZIP)
    data = json.loads(z.read("stack/fixed_input/runs/20261119T020200Z-return-payments/minorcircuit_22187.json"))
    # Inspect keys
    terms = []
    if "terms" in data:
        for t in data["terms"]:
            terms.append((int(t[0]), int(t[1]), int(t[2])))
    else:
        print("minorcircuit keys:", list(data.keys()))
    return data

# 3. Build exact 99-term mul24 (11 places of GF(16) x 9)
def build_mul24_99():
    def mul16(a, b):
        r = 0
        for i in range(4):
            if (b >> i) & 1: r ^= a << i
        for i in range(6, 3, -1):
            if (r >> i) & 1: r ^= 0b10011 << (i - 4)
        return r
    # Embed GF(16) into GF(2^12) inside GF(2^24)
    g16 = next(x for x in range(2, 4096) if (mul12(mul12(mul12(x, x), x), x) ^ x ^ 1) == 0)
    sub16 = [1, g16, mul12(g16, g16), mul12(mul12(g16, g16), g16)]
    # Find deg-6 generator over GF(16) in GF(2^24)
    for cand in range(4096, 4096 + 200):
        cols = []
        tp = 1
        for d in range(6):
            for c in sub16: cols.append(mul24(tp, c))
            tp = mul24(tp, cand)
        try:
            to_t = inv_gf2_cols(cols, 24); break
        except StopIteration:
            continue
    # 11 places of P^1(GF(16)): 0..9 and inf (None)
    places = list(range(10)) + [None]
    ev = []
    for p in places:
        f = [0, 0, 0, 0]
        for bit in range(24):
            coord = sum(parity(to_t[k] & (1 << bit)) << k for k in range(24))
            if p is None:
                val = (coord >> 20) & 15
            else:
                val = 0; pp = 1
                for d in range(6):
                    cd = (coord >> (4 * d)) & 15
                    val ^= mul16(cd, pp)
                    pp = mul16(pp, p)
            for b in range(4):
                if (val >> b) & 1: f[b] |= 1 << bit
        ev.append(tuple(f))
    rows, rhs = [], []
    for i in range(24):
        for j in range(24):
            rv = 0
            for pidx, f in enumerate(ev):
                ap = sum(((f[b] >> i) & 1) << b for b in range(4))
                bp = sum(((f[b] >> j) & 1) << b for b in range(4))
                ab = mul16(ap, bp)
                for b in range(4):
                    if (ab >> b) & 1: rv |= 1 << (4 * pidx + b)
            rows.append(rv); rhs.append(mul24(1 << i, 1 << j))
    W = solve_gf2(rows, rhs, 44)
    # 9-term GF(16) bilinear mul
    a0, a1, b0, b1 = 1, 12, 14, 8
    gf16_9 = []
    for (x0, x1, o0, o1) in [(a0, a1, 3, 10), (b0, b1, 6, 7), (a0^b0, a1^b1, 2, 12)]:
        gf16_9.append((x0, x0, o0 ^ o1))
        gf16_9.append((x1, x1, o0))
        gf16_9.append((x0 ^ x1, x0 ^ x1, o1))
    # Verify gf16_9
    for i in range(4):
        for j in range(4):
            got = 0
            for u, v, w in gf16_9:
                if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
            assert got == mul16(1 << i, 1 << j)
    terms = []
    for pidx, f in enumerate(ev):
        ws = W[4*pidx:4*pidx+4]
        for lu, rv, wt in gf16_9:
            u = 0
            for b in range(4):
                if (lu >> b) & 1: u ^= f[b]
            v = 0
            for b in range(4):
                if (rv >> b) & 1: v ^= f[b]
            w = 0
            for b in range(4):
                if (wt >> b) & 1: w ^= ws[b]
            terms.append((u, v, w))
    # Verify mul24_99 on all 576 basis pairs
    for i in range(24):
        for j in range(24):
            got = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
            assert got == mul24(1 << i, 1 << j)
    return terms

m12 = build_mul12_42()
print("Built verified mul12_42:", len(m12))
with open(WS / "seed_mul12_42.txt", "w") as fp:
    fp.write(f"12 12 12 {len(m12)}\n")
    for u, v, w in m12: fp.write(f"{u} {v} {w}\n")

m24 = build_mul24_99()
print("Built verified mul24_99:", len(m24))
with open(WS / "seed_mul24_99.txt", "w") as fp:
    fp.write(f"24 24 24 {len(m24)}\n")
    for u, v, w in m24: fp.write(f"{u} {v} {w}\n")

# Build aligned166 in the NEW 99+42+42=183 GF(2^24) basin!
# Remember aligned_wronskian.py:
#   Inputs: z in GF(2^24), n in GF(2^24)
#   Outputs (48 bits): out1 = Z^2 * n (24 bits), out2 = residual(t, Z, n) = (t*Z + conj(Z))*n + conj(Z*n) (24 bits)
# Wait: in aligned coordinates (x, y) of Z and (u, v) of n (with k=1 absorbed into u!):
#   out1 = Z^2 * n = mul24(sq24(Z), n)  [99 terms!!]
#   out2 = U*(x*u) + V*(y*v)            [42 + 42 = 84 terms!!]
# Let's check with an ACTUAL physical t from #47's source_fusion166.json!
z = zipfile.ZipFile(SRC_ZIP)
sf166 = json.loads(z.read("stack/fixed_input/runs/20261119T020200Z-return-payments/source_fusion166.json"))
print("source_fusion166 keys:", list(sf166.keys())[:10])
mc_data = load_paired62()
print("minorcircuit keys:", list(mc_data.keys())[:10])
# Extract one physical aligned166 target tensor (using aligned_wronskian.py exact formula on a valid t)!
# Let's find a valid t (where residual(t, z, n) has 2 roots!)
def conj24(a): return (a & 4095) ^ (a >> 12) | ((a >> 12) << 12)
def norm24(a): return mul24(a, conj24(a)) & 4095
def inv24(a):
    n = norm24(a)
    in_ = inv12(n)
    c = conj24(a)
    return mul12(c & 4095, in_) | (mul12(c >> 12, in_) << 12)
def res24(t, zz, nn):
    return mul24(mul24(t, zz) ^ conj24(zz), nn) ^ conj24(mul24(zz, nn))

# Pick first valid t with 2 roots
valid_t = None; roots_t = None
for u in range(1, 200):
    t = u | (1 << 12)
    rts = []
    for zz in [1] + [(x | (1 << 12)) for x in range(4096)]:
        arg = mul24(t, zz) ^ conj24(zz)
        if norm24(arg) == norm24(zz):
            ratio = mul24(conj24(zz), inv24(arg))
            nn = 1 ^ ratio if ratio != 1 else 1
            if res24(t, zz, nn) == 0 and nn != 0:
                rts.append((zz, nn))
    if len(rts) == 2:
        valid_t, roots_t = t, rts
        break
print(f"Found physical aligned chart t={valid_t}, roots={roots_t}")
(z0, n1), (z1, n0) = roots_t
# Compute coordinate maps (z -> (x, y)) and (n -> (u, v))
def build_coord_map(v0, v1):
    # v = x * v0 + y * v1 (x, y in GF(2^12))
    # cols: x*v0 for x=1<<j (j=0..11), y*v1 for y=1<<j (j=0..11)
    cols = [mul24(1 << j, v0) for j in range(12)] + [mul24(1 << j, v1) for j in range(12)]
    return inv_gf2_cols(cols, 24)
to_xy = build_coord_map(z0, z1)
to_uv = build_coord_map(n0, n1)
U_c = res24(valid_t, z0, n0)
V_c = res24(valid_t, z1, n1)
# Verify out2 = U_c * (x*u) ^ V_c * (y*v)
for zz in [1, 7, 4096, 123456]:
    for nn in [1, 13, 8192, 654321]:
        xy = sum(parity(to_xy[k] & zz) << k for k in range(24))
        uv = sum(parity(to_uv[k] & nn) << k for k in range(24))
        x, y = xy & 4095, xy >> 12
        u, v = uv & 4095, uv >> 12
        got2 = mul24(U_c, mul12(x, u)) ^ mul24(V_c, mul12(y, v))
        assert got2 == res24(valid_t, zz, nn)
print("Verified exact aligned166 U_c*(xu) + V_c*(yv) formula!")

# Build 183-term seed for aligned166 in the NEW GF(2^24) 99-basin!
# Part 1 (99 terms): out1 = Z^2 * n (bits 0..23 of w)
# Precompute Z -> Z^2 binary columns on 24 bits:
sq24_cols = [mul24(1 << j, 1 << j) for j in range(24)]
def pullback(mask, cols, nbits):
    # Given linear functional mask on output of linear map (with columns cols), return functional on input
    out = 0
    for j in range(nbits):
        if parity(mask & cols[j]): out |= 1 << j
    return out

terms_183 = []
for u, v, w in m24:
    u_sq = pullback(u, sq24_cols, 24)
    terms_183.append((u_sq, v, w))

# Part 2 (42 terms): U_c * (x * u) -> bits 24..47 of w
# cols of x from z: to_xy[0..11] are rows of x! Wait: row k of x is to_xy[k], so mask m on x pulls back to xor_{k in m} to_xy[k]!
def pullback_rows(mask, rows):
    out = 0
    for k in range(len(rows)):
        if (mask >> k) & 1: out ^= rows[k]
    return out

for u, v, w in m12:
    uz = pullback_rows(u, to_xy[:12])
    vn = pullback_rows(v, to_uv[:12])
    w24 = mul24(U_c, w)
    terms_183.append((uz, vn, w24 << 24))
# Part 3 (42 terms): V_c * (y * v) -> bits 24..47 of w
for u, v, w in m12:
    uz = pullback_rows(u, to_xy[12:])
    vn = pullback_rows(v, to_uv[12:])
    w24 = mul24(V_c, w)
    terms_183.append((uz, vn, w24 << 24))

# Verify terms_183 on ALL 576 basis pairs!
for i in range(24):
    for j in range(24):
        got = 0
        for u, v, w in terms_183:
            if ((u >> i) & 1) and ((v >> j) & 1): got ^= w
        zz, nn = 1 << i, 1 << j
        exp1 = mul24(mul24(zz, zz), nn)
        exp2 = res24(valid_t, zz, nn)
        assert got == (exp1 | (exp2 << 24))
print("VERIFIED 183-term aligned166 NEW GF(2^24) 99-BASIN SEED on 576/576 basis pairs!")
with open(WS / "seed_aligned166_basin99.txt", "w") as fp:
    fp.write(f"24 24 48 {len(terms_183)}\n")
    for u, v, w in terms_183: fp.write(f"{u} {v} {w}\n")

# Also export paired62 from minorcircuit_22187.json if possible!
if "left" in mc_data and "right" in mc_data and "out" in mc_data:
    p62 = list(zip(mc_data["left"], mc_data["right"], mc_data["out"]))
elif "rows" in mc_data:
    p62 = mc_data["rows"]
else:
    # Print a tiny sample
    k0 = list(mc_data.keys())[0]
    print("Sample minorcircuit:", k0, str(mc_data[k0])[:200])
    p62 = None
if p62:
    print("Loaded paired62:", len(p62))
