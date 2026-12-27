"""Test rank of GF(16) outer-2x2 with Frobenius squaring:
  (u0, u1) x (v0, v1) -> (u0*v0, u1*v0^2, u1*v1, u0*v1^2)
and ALSO plain GF(16) outer-2x2 (u0*v0, u0*v1, u1*v0, u1*v1) via dqi_anneal_crush.exe!
"""
import subprocess, tempfile
from pathlib import Path

# GF(16) = GF(2)[x]/(x^4 + x + 1), mod 0b10011 = 19
def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def sq16(a): return mul16(a, a)

# 9-AND seed for GF(16) multiplication (from GF(4)[s]/(s^2+s+w)):
# Build exact 9-term bilinear decomposition of mul16:
# Wait: GF(4) subfield in GF(16) = {0, 1, w, w^2}, find w with w^2+w+1=0:
w = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
# Basis [1, w, t, w*t] with t = 2:
B = [1, w, 2, mul16(w, 2)]
# Express each x in 0..15 in basis B:
def to_gf4_pair(x):
    for c0 in range(2):
        for c1 in range(2):
            for c2 in range(2):
                for c3 in range(2):
                    if ((c0*B[0])^(c1*B[1])^(c2*B[2])^(c3*B[3])) == x:
                        return (c0 | (c1<<1)), (c2 | (c3<<1))
    raise RuntimeError

# Karatsuba over GF(4) (3 GF(4) muls x 3 GF(2) ANDs = 9 ANDs!)
# t^2 = l0 + l1*t in GF(4):
t2 = to_gf4_pair(mul16(2, 2))
def gf4_mul(x, y):
    x0, x1, y0, y1 = x&1, x>>1, y&1, y>>1
    return ((x0&y0)^(x1&y1)) | (((x0&y1)^(x1&y0)^(x1&y1))<<1)

def gf16_seed9():
    # Compute 9 bilinear terms (u_mask, v_mask, w_mask) for mul16(a, b)
    # Using basis coords:
    coords = [to_gf4_pair(1<<i) for i in range(4)]
    # 3 Karatsuba slots over GF(4): slot 0 = a0*b0, slot 1 = a1*b1, slot 2 = (a0^a1)*(b0^b1)
    # Wait: a*b = (a0*b0 + t2[0]*a1*b1) + (a0*b1 + a1*b0 + t2[1]*a1*b1)*t
    #           = a0*b0*(1 + t) + a1*b1*(t2[0] + (t2[1]^1)*t) + (a0^a1)*(b0^b1)*t
    def from_gf4_pair(p0, p1):
        v = 0
        if p0 & 1: v ^= B[0]
        if p0 & 2: v ^= B[1]
        if p1 & 1: v ^= B[2]
        if p1 & 2: v ^= B[3]
        return v
    slots = [
        (lambda c: c[0], lambda r: from_gf4_pair(r, r)),
        (lambda c: c[1], lambda r: from_gf4_pair(gf4_mul(t2[0], r), gf4_mul(t2[1]^1, r))),
        (lambda c: c[0]^c[1], lambda r: from_gf4_pair(0, r)),
    ]
    terms = []
    for ext_fn, out_fn in slots:
        m0 = sum(((ext_fn(coords[i]) & 1) << i) for i in range(4))
        m1 = sum((((ext_fn(coords[i]) >> 1) & 1) << i) for i in range(4))
        m2 = m0 ^ m1
        # GF(4) mul: (x0&y0)*(1), (x1&y1)*(1^w), ((x0^x1)&(y0^y1))*(w) -> wait:
        # lo = x0y0 ^ x1y1, hi = x0y1 ^ x1y0 ^ x1y1 = (x0^x1)(y0^y1) ^ x0y0
        # so r = (x0y0)*(1+w) ^ (x1y1)*(1) ^ ((x0^x1)(y0^y1))*(w)
        terms.append((m0, m0, out_fn(3)))
        terms.append((m1, m1, out_fn(1)))
        terms.append((m2, m2, out_fn(2)))
    # Verify!
    for a in range(16):
        for b in range(16):
            acc = 0
            for u, v, ww in terms:
                if ((a & u).bit_count() & 1) & ((b & v).bit_count() & 1):
                    acc ^= ww
            assert acc == mul16(a, b)
    return terms

s9 = gf16_seed9()
print("Verified 9-AND GF(16) mul!")

# Build linear mask transform for sq16: (sq16(v) & mask).bit_count()&1 == (v & sq_adj(mask)).bit_count()&1
def sq_adj(mask):
    out = 0
    for i in range(4):
        if (sq16(1<<i) & mask).bit_count() & 1:
            out |= 1 << i
    return out

out_dir = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\tensors")
out_dir.mkdir(exist_ok=True)

# 1. Plain outer2x2 over GF(16): (u0*v0, u0*v1, u1*v0, u1*v1) -> 36-term seed
def write_seed(path, na, nb, nc, terms):
    lines = [f"{na} {nb} {nc} {len(terms)}"]
    for u, v, w in terms:
        lines.append(f"{u:x} {v:x} {w:x}")
    path.write_text("\n".join(lines) + "\n")

plain_terms = []
for u, v, ww in s9:
    plain_terms.append((u, v, ww))
    plain_terms.append((u, v << 4, ww << 4))
    plain_terms.append((u << 4, v, ww << 8))
    plain_terms.append((u << 4, v << 4, ww << 12))
write_seed(out_dir / "outer2x2_gf16_plain_36.txt", 8, 8, 16, plain_terms)

# 2. Frobenius lockstep over GF(16): (u0*v0, u1*v0^2, u1*v1, u0*v1^2) -> 36-term seed
frob_terms = []
for u, v, ww in s9:
    vs = sq_adj(v)
    frob_terms.append((u, v, ww))
    frob_terms.append((u << 4, vs, ww << 4))
    frob_terms.append((u << 4, v << 4, ww << 8))
    frob_terms.append((u, vs << 4, ww << 12))
write_seed(out_dir / "outer2x2_gf16_frob_36.txt", 8, 8, 16, frob_terms)

# 3. Single-pass (u0*v0, u1*v0^2) over GF(16): 8 x 4 -> 8 -> 18-term seed
single_frob = []
for u, v, ww in s9:
    vs = sq_adj(v)
    single_frob.append((u, v, ww))
    single_frob.append((u << 4, vs, ww << 4))
write_seed(out_dir / "pair_gf16_frob_18.txt", 8, 4, 8, single_frob)

# Run dqi_anneal_crush.exe for 5s each!
exe = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\dqi_anneal_crush.exe"
for name, fn in [
    ("outer2x2_gf16_plain", "outer2x2_gf16_plain_36.txt"),
    ("outer2x2_gf16_frob", "outer2x2_gf16_frob_36.txt"),
    ("pair_gf16_frob", "pair_gf16_frob_18.txt"),
]:
    res = subprocess.run([exe, str(out_dir / fn), name, "8", str(out_dir), "42"], capture_output=True, text=True)
    print(f"=== {name} ===")
    print(res.stdout[-500:] if len(res.stdout) > 500 else res.stdout)
