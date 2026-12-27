# SPDX-License-Identifier: Apache-2.0
"""Generate exact 24x24->48 GF(2) seed tensors for half('A') (183 T) and half('B') (198 T)."""
import json
from pathlib import Path

ROOT = Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b')
OUT = ROOT / 'research_probes' / 'half_crush'
OUT.mkdir(parents=True, exist_ok=True)

EXP = [1]
for _ in range(4094):
    x = EXP[-1] << 1
    EXP.append(x ^ (0x1053 if x & 4096 else 0))
LOG = [0] * 4096
for i, v in enumerate(EXP):
    LOG[v] = i
EXP += EXP
def fmul(a, b): return EXP[LOG[a] + LOG[b]] if a and b else 0
def fsqrt(a): return EXP[(2048 * LOG[a]) % 4095] if a else 0
DELTA = 2048
def kmul(a, b):
    a0, a1, b0, b1 = a & 4095, a >> 12, b & 4095, b >> 12
    aa, bb = fmul(a0, b0), fmul(a1, b1)
    return (aa ^ fmul(DELTA, bb)) | ((fmul(a0 ^ a1, b0 ^ b1) ^ aa) << 12)
def ksqrt(x):
    y1 = fsqrt(x >> 12)
    return fsqrt((x & 4095) ^ fmul(DELTA, fmul(y1, y1))) | (y1 << 12)
def pull(mask, cols):
    return sum((((mask & c).bit_count() & 1) << i) for i, c in enumerate(cols))

# Load 42-T mul12 from tower_terms.json and 99-T kmul24 via standard GF(4) 33-place or existing seed!
tt = json.loads((ROOT / 'tower_terms.json').read_text())
mul12 = [(int(u), int(v), int(w)) for u, v, w in tt['terms']]
assert len(mul12) == 42

# Load 99-T kmul24 from wave2_multiout/seeds or build from scratch!
seed_dir = Path(r'D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\seeds')
print('Available seeds:', [p.name for p in seed_dir.glob('*')] if seed_dir.exists() else 'none')

# Build 99-T kmul24 directly from GF(4) 33-place OR read seeds/kmul99.txt if present
kmul99_path = None
if kmul99_path is None:
    # Build 99-T kmul24 directly from polarized_gf16_kernels / best_gf24_conj_R154!
    # Wait: best_gf24_conj_R154 has 154 terms; even cleaner, let's get 99-T from gf24_nested_norm or 33-place GF(4)!
    # Quick exact 33-place GF(4) construction for GF(2^24) (deg 12 over GF(4) -> 5 P^1 + 3 quad + 5 cubic? No, use 11 P^1(GF(16)) x 9-T GF(16) = 99 T!):
    def mul16(a, b):
        r = 0
        for i in range(4):
            if (b >> i) & 1: r ^= a << i
        for i in range(6, 3, -1):
            if (r >> i) & 1: r ^= 0x13 << (i - 4)
        return r
    def pow16(a, e):
        r = 1
        for _ in range(e): r = mul16(r, a)
        return r
    # GF(16) inside GF(2^12)
    g16 = next(x for x in range(2, 4096) if (fmul(fmul(x, x), fmul(x, x)) ^ x ^ 1) == 0)
    gp = [1, g16, fmul(g16, g16), fmul(fmul(g16, g16), g16)]
    phi16 = [0]*16
    for p in range(16):
        v = 0
        for b in range(4):
            if (p >> b) & 1: v ^= gp[b]
        phi16[p] = v
    def inv_gf2(cols, n):
        rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) | (1 << (n + i)) for i in range(n)]
        for i in range(n):
            piv = next((r for r in range(i, n) if (rows[r] >> i) & 1), None)
            if piv is None: raise ValueError('singular')
            rows[i], rows[piv] = rows[piv], rows[i]
            for r in range(n):
                if r != i and ((rows[r] >> i) & 1): rows[r] ^= rows[i]
        return [r >> n for r in rows]
    # Find generator t of GF(2^24) / GF(16) (deg 6)
    for cand in range(4096, 8192):
        cols = []
        tp = 1
        for _ in range(6):
            for b in range(4): cols.append(kmul(phi16[1 << b], tp))
            tp = kmul(tp, cand)
        try:
            to_p = inv_gf2(cols, 24)
            break
        except ValueError:
            continue
    def to_poly6(x):
        c = sum((((to_p[k] & x).bit_count() & 1) << k) for k in range(24))
        return [(c >> (4 * j)) & 15 for j in range(6)]
    places11 = list(range(10)) + [None]
    ev_f = []
    for pt in places11:
        fs = [0]*4
        for bit in range(24):
            cs = to_poly6(1 << bit)
            val = cs[5] if pt is None else 0
            if pt is not None:
                for j in range(6): val ^= mul16(cs[j], pow16(pt, j))
            for k in range(4):
                if (val >> k) & 1: fs[k] |= 1 << bit
        ev_f.append(fs)
    # Solve 576 x 44 for W
    pivs = {}
    for i in range(24):
        for j in range(24):
            rv = 0
            for pi, fs in enumerate(ev_f):
                ap = sum((((fs[k] >> i) & 1) << k) for k in range(4))
                bp = sum((((fs[k] >> j) & 1) << k) for k in range(4))
                ab = mul16(ap, bp)
                for k in range(4):
                    if (ab >> k) & 1: rv |= 1 << (4 * pi + k)
            rh = kmul(1 << i, 1 << j)
            while rv:
                b = rv.bit_length() - 1
                if b in pivs: rv ^= pivs[b][0]; rh ^= pivs[b][1]
                else: pivs[b] = (rv, rh); break
            else: assert rh == 0
    assert len(pivs) == 44
    W = [0]*44
    for b in range(44):
        rv, rh = pivs[b]
        for b2 in range(b):
            if (rv >> b2) & 1: rv ^= pivs[b2][0]; rh ^= pivs[b2][1]
        pivs[b] = (rv, rh); W[b] = rh
    # 9-term GF(16) bilinear mul (3 Karatsuba of 3-T GF(4) over GF(16) = 9 terms!)
    w4_16 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
    # basis [1, w4_16, 2, 2*w4_16]
    b16 = [1, w4_16, 2, mul16(2, w4_16)]
    to16 = inv_gf2(b16, 4)
    def gf4_mul(a, b):
        r = 0
        for i in range(2):
            if (b >> i) & 1: r ^= a << i
        return r ^ 7 if r & 4 else r
    gf4_terms = [(1, 1, 1), (2, 2, 3), (3, 3, 2)] # Wait verify!
    # Check GF(4) mod x^2+x+1: 1*1=1, 2*2=3, 3*3=2 -> (1,1,1): a0b0 -> bit0; (2,2,3): a1b1 -> bit0^bit1; (3,3,2): (a0^a1)(b0^b1) -> bit1! Wait:
    # (a0+a1w)(b0+b1w) = (a0b0+a1b1) + (a0b1+a1b0+a1b1)w = (a0b0+a1b1) + ((a0+a1)(b0+b1)+a0b0)w!
    gf4_terms = [(1, 1, 3), (2, 2, 1), (3, 3, 2)]
    for a in range(4):
        for b in range(4):
            g = 0
            for u, v, w in gf4_terms:
                if ((u & a).bit_count() & 1) and ((v & b).bit_count() & 1): g ^= w
            assert g == gf4_mul(a, b)
    # Karatsuba for deg-1 poly over GF(4) mod (2^2 + c1*2 + c0)
    # 2^2 = 4 in GF(16); express 4 in basis b16
    c4 = sum((((to16[k] & 4).bit_count() & 1) << k) for k in range(4))
    z0, z1 = c4 & 3, c4 >> 2
    # Wait: just solve 9-term GF(16) by evaluating at 0, 1, inf over GF(4)!
    gf16_terms = []
    # (A0 + A1*X)(B0 + B1*X) = A0B0 + ((A0+A1)(B0+B1) + A0B0 + A1B1)*X + A1B1*(z0 + z1*X)
    # = A0B0*(1+X) + (A0+A1)(B0+B1)*X + A1B1*(z0 + (z1+1)*X)
    def emb4(x): return (1 if x & 1 else 0) ^ (w4_16 if x & 2 else 0)
    for mode, out_fac in ((0, 1 ^ 2), (1, 2), (2, emb4(z0) ^ mul16(emb4(z1 ^ 1), 2))):
        # mode 0: A0, mode 1: A0^A1, mode 2: A1
        f0 = (to16[0] if mode in (0, 1) else 0) ^ (to16[2] if mode in (1, 2) else 0)
        f1 = (to16[1] if mode in (0, 1) else 0) ^ (to16[3] if mode in (1, 2) else 0)
        for u, v, w in gf4_terms:
            U = (f0 if u & 1 else 0) ^ (f1 if u & 2 else 0)
            V = (f0 if v & 1 else 0) ^ (f1 if v & 2 else 0)
            W16 = mul16(out_fac, emb4(w))
            gf16_terms.append((U, V, W16))
    for a in range(16):
        for b in range(16):
            g = 0
            for u, v, w in gf16_terms:
                if ((u & a).bit_count() & 1) and ((v & b).bit_count() & 1): g ^= w
            assert g == mul16(a, b)
    kmul99 = []
    for pi, fs in enumerate(ev_f):
        for u, v, w in gf16_terms:
            U = sum(fs[k] for k in range(4) if (u >> k) & 1)
            V = sum(fs[k] for k in range(4) if (v >> k) & 1)
            # XOR!
            U = V = O = 0
            for k in range(4):
                if (u >> k) & 1: U ^= fs[k]
                if (v >> k) & 1: V ^= fs[k]
                if (w >> k) & 1: O ^= W[4 * pi + k]
            kmul99.append((U, V, O))
    assert len(kmul99) == 99
    for i in range(24):
        for j in range(24):
            g = 0
            for u, v, w in kmul99:
                if ((u >> i) & 1) and ((v >> j) & 1): g ^= w
            assert g == kmul(1 << i, 1 << j)
    print('Constructed & verified 99-T kmul24 cleanly!')

# 1) half('A'): inputs u = (u0, u1) [24 bits], n = (n0, n1) [24 bits]
#    outputs: out_lo = kmul(u, n) [bits 0..23], out_hi = (fsqrt(u1)*n0) | ((fsqrt(u1)*n1)<<12) [bits 24..47]
#    Seed: 99-T kmul24 + 2 x 42-T mul12 = 183 T!
sqrt_cols = [fsqrt(1 << i) for i in range(12)]
halfA = list(kmul99)
for u, v, w in mul12:
    u_sqrt = pull(u, sqrt_cols) << 12
    halfA.append((u_sqrt, v, w << 24))
    halfA.append((u_sqrt, v << 12, w << 36))
assert len(halfA) == 183
for i in range(24):
    for j in range(24):
        g = 0
        for u, v, w in halfA:
            if ((u >> i) & 1) and ((v >> j) & 1): g ^= w
        ui, nj = 1 << i, 1 << j
        s1 = fsqrt(ui >> 12)
        exp = kmul(ui, nj) | (fmul(s1, nj & 4095) << 24) | (fmul(s1, nj >> 12) << 36)
        assert g == exp
with (OUT / 'halfA_183.txt').open('w') as f:
    f.write('24 24 48 183\n')
    for u, v, w in halfA: f.write(f'{u:x} {v:x} {w:x}\n')
print('Wrote verified halfA_183.txt (576/576 basis pairs OK)!')

# 2) half('B') for a=1, b=0 (kap(1)^kap(0) = 6):
#    PB in node_view(a): u = PB(alpha_a) = (c0 + 2a*c1, c1)
#    Z = ksqrt(u) + sqrt(s)*sqrt(u1)  where s = kap(a)^kap(b)!
def kap(i): t = 2*i; return DELTA ^ fmul(t, t) ^ t
s01 = kap(1) ^ kap(0)
sc = fsqrt(s01)
Z_cols = [ksqrt(1 << i) ^ (fmul(sc, fsqrt((1 << i) >> 12))) for i in range(24)]
halfB = list(kmul99)
for u, v, w in kmul99:
    halfB.append((pull(u, Z_cols), v, w << 24))
assert len(halfB) == 198
for i in range(24):
    for j in range(24):
        g = 0
        for u, v, w in halfB:
            if ((u >> i) & 1) and ((v >> j) & 1): g ^= w
        ui, nj = 1 << i, 1 << j
        exp = kmul(ui, nj) | (kmul(Z_cols[i], nj) << 24)
        assert g == exp
with (OUT / 'halfB_s6_198.txt').open('w') as f:
    f.write('24 24 48 198\n')
    for u, v, w in halfB: f.write(f'{u:x} {v:x} {w:x}\n')
print('Wrote verified halfB_s6_198.txt (576/576 basis pairs OK)!')
