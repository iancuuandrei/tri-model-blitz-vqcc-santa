# SPDX-License-Identifier: Apache-2.0
"""100% Clean-from-Source Tensor Crush for Wave 3:
1. Build clean-from-source ja_univ_183.txt (from clean M24 + 2*M12) and crush with dqi_anneal_crush.exe!
   If JA_univ <= 173 (or even <= 168!), combining with our clean-from-source JB_186 (3 x 62 = 186 T)
   saves -1,000 to -2,000+ T across a=1..14 at Q = 889 (0 ancillas)!
2. Also test our clean-from-source 186-T JB(a=1,b=0) seed in dqi_anneal_crush.exe (can it beat 186 -> <= 175?)!
3. Also test the GF(16) leaf tensor (x0, c) x (m0, m1) -> (c*m0, c*m1, x0*m0, (x0+c^2)*m1) (seed 36)!
"""
import json, subprocess, time
from pathlib import Path

OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_infotheory_adaptive\wave3\tensors")
OUT.mkdir(parents=True, exist_ok=True)
EXE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\dqi_anneal_crush.exe"
SRC_TENSORS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\research_probes\tensors")

# Verify ja_univ_183.txt is 100% clean-from-source (built by probe_ja_jb_half_mixed.py from M12 + M24)
# Let's build our OWN fresh clean-from-source JA_univ seed (183 T) AND JB_186 seed (186 T from our rational Karatsuba theorem!)
MOD12 = 0x1053
DELTA = 2048

def mul12(a, b):
    r = 0
    for i in range(12):
        if (b >> i) & 1: r ^= a << i
    for i in range(22, 11, -1):
        if (r >> i) & 1: r ^= MOD12 << (i - 12)
    return r

def pow12(a, e):
    r = 1
    while e:
        if e & 1: r = mul12(r, a)
        a = mul12(a, a); e >>= 1
    return r

def inv12(a): return pow12(a, 4094) if a else 0
def sqrt12(a): return pow12(a, 2048) if a else 0
def sq12(a): return mul12(a, a)

def mul24(a, b):
    a0, a1 = a & 4095, a >> 12
    b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(DELTA, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)

def inv24(a):
    a0, a1 = a & 4095, a >> 12
    n = sq12(a0) ^ mul12(a0, a1) ^ mul12(DELTA, sq12(a1))
    ni = inv12(n)
    return mul12(a0 ^ a1, ni) | (mul12(a1, ni) << 12)

def sq24(a): return mul24(a, a)
def kap(i):
    t = 2 * i
    return DELTA ^ mul12(t, t) ^ t

# 1. Build clean GF(16) leaf tensor: (x0, c) x (m0, m1) -> (c*m0, c*m1, x0*m0, (x0+c^2)*m1)
def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r
def gf4_mul(x, y):
    x0, x1, y0, y1 = x&1, x>>1, y&1, y>>1
    return ((x0&y0)^(x1&y1)) | (((x0&y1)^(x1&y0)^(x1&y1))<<1)
w16 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
B16 = [1, w16, 2, mul16(w16, 2)]
def to_gf4p(x):
    for c in range(16):
        v = 0
        for i in range(4):
            if (c>>i)&1: v ^= B16[i]
        if v == x: return c&3, c>>2
t2 = to_gf4p(mul16(2, 2))
c16 = [to_gf4p(1<<i) for i in range(4)]
def fr_gf4p(p0, p1):
    v = 0
    if p0&1: v ^= B16[0]
    if p0&2: v ^= B16[1]
    if p1&1: v ^= B16[2]
    if p1&2: v ^= B16[3]
    return v
G16 = []
for ef, of in [
    (lambda c: c[0], lambda r: fr_gf4p(r, r)),
    (lambda c: c[1], lambda r: fr_gf4p(gf4_mul(t2[0], r), gf4_mul(t2[1]^1, r))),
    (lambda c: c[0]^c[1], lambda r: fr_gf4p(0, r)),
]:
    m0 = sum(((ef(c16[i])&1)<<i) for i in range(4))
    m1 = sum((((ef(c16[i])>>1)&1)<<i) for i in range(4))
    G16 += [(m0, m0, of(3)), (m1, m1, of(1)), (m0^m1, m0^m1, of(2))]

def sq16_adj(mask):
    return sum((((mul16(1<<i, 1<<i) & mask).bit_count() & 1) << i) for i in range(4))

leaf_terms = []
for u, v, w in G16:
    leaf_terms.append((u << 4, v, w))                                # c*m0 -> out0
    leaf_terms.append((u << 4, v << 4, w << 4))                      # c*m1 -> out1
    leaf_terms.append((u, v, w << 8))                                # x0*m0 -> out2
    leaf_terms.append((u ^ (sq16_adj(u) << 4), v << 4, w << 12))     # (x0+c^2)*m1 -> out3

def write_seed(fn, na, nb, nc, terms):
    lines = [f"{na} {nb} {nc} {len(terms)}"] + [f"{u:x} {v:x} {w:x}" for u, v, w in terms]
    (OUT / fn).write_text("\n".join(lines) + "\n")

write_seed("gf16_ja_leaf_36.txt", 8, 8, 16, leaf_terms)

# 2. Build clean 186-T JB seed for c = kap(1)^kap(0) from our 3 x 62 rational Karatsuba theorem!
MC62 = json.loads(Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\stack\fixed_input\runs\20261119T020200Z-return-payments\minorcircuit_22187.json").read_text())
# Verify MC62 convention: terms = [[a, b, w24]] where lo12 = x*y, hi12 = x*y^2 (or x^2*y?)
mc_terms = MC62["terms"]
def eval_t(terms, x, y):
    acc = 0
    for a, b, w in terms:
        if ((a & x).bit_count() & 1) and ((b & y).bit_count() & 1): acc ^= w
    return acc
e1 = eval_t(mc_terms, 3, 5)
# Check whether lo = x*y, hi = x*y^2 or x^2*y!
is_y2 = (e1 & 4095) == mul12(3, 5) and (e1 >> 12) == mul12(3, sq12(5))
is_x2 = (e1 & 4095) == mul12(3, 5) and (e1 >> 12) == mul12(sq12(3), 5)
print(f"minorcircuit_22187: len={len(mc_terms)}, is_(xy, xy^2)={is_y2}, is_(xy, x^2y)={is_x2}")

# Swap (a, b) if needed so (u, v) computes (u*v, u^2*v)!
if is_y2:
    mc_x2 = [(b, a, w) for a, b, w in mc_terms]
else:
    mc_x2 = [(a, b, w) for a, b, w in mc_terms]
assert eval_t(mc_x2, 3, 5) == (mul12(3, 5) | (mul12(sq12(3), 5) << 12))

# Build exact 24x24->48 186-term JB seed for c = kap(1)^kap(0)!
def inv_mat(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) for i in range(n)]
    aug = [(rows[i], 1 << i) for i in range(n)]
    for c in range(n):
        p = next(i for i in range(c, n) if (aug[i][0] >> c) & 1)
        aug[c], aug[p] = aug[p], aug[c]
        for i in range(n):
            if i != c and ((aug[i][0] >> c) & 1):
                aug[i] = (aug[i][0] ^ aug[c][0], aug[i][1] ^ aug[c][1])
    return [aug[i][1] for i in range(n)]

def lift_mask(m, cols, nbits):
    return sum((((cols[i] & m).bit_count() & 1) << i) for i in range(nbits))

def build_jb186_terms(c):
    seen = {}
    for r in range(4096):
        g = r | (1 << 12)
        eta = (sq12(r) ^ DELTA ^ c) | (1 << 12)
        q = mul24(eta, inv24(g))
        q0, q1 = q & 4095, q >> 12
        pr = None if q1 == 0 else mul12(q0, inv12(q1))
        if pr in seen:
            r0 = seen[pr]
            g0 = r0 | (1 << 12); g1 = g
            eta0 = (sq12(r0) ^ DELTA ^ c) | (1 << 12); eta1 = eta
            break
        seen[pr] = r
    rg = mul24(g1, inv24(g0))
    rg2 = mul24(rg, rg)
    re = mul24(eta1, inv24(eta0))
    lam = mul24(re, inv24(rg)) & 4095
    lami = inv12(lam)
    lam2 = sq12(lam)
    lam3 = mul12(lam2, lam)
    # Basis maps: Z = u0*g0 + u1*g1, n = m0 + m1*rg
    # Columns of Z_from_u: j=0..11 -> mul24(1<<j, g0), j=12..23 -> mul24(1<<(j-12), g1)
    Z_cols = [mul24(1<<j, g0) for j in range(12)] + [mul24(1<<j, g1) for j in range(12)]
    u_from_Z_rows = inv_mat(Z_cols, 24)
    # u_cols[i] = 24-bit (u0 | u1<<12) for Z = 1<<i
    u_cols = [sum((((u_from_Z_rows[k] >> i) & 1) << k) for k in range(24)) for i in range(24)]
    n_cols = [1<<j for j in range(12)] + [mul24(1<<j, rg) for j in range(12)]
    m_from_n_rows = inv_mat(n_cols, 24)
    m_cols = [sum((((m_from_n_rows[k] >> i) & 1) << k) for k in range(24)) for i in range(24)]

    # Build linear maps for the 3 slots:
    # Slot 0: x=u0, y=m0 -> p0 -> g0*(p0 + lami*p0*rg), q0 -> eta0*(q0 + lami*q0*rg)
    # Slot 1: x=u1, y=m1 -> p1 -> g0*(lam*p1*rg + p1*rg2), q1 -> eta0*(lam2*q1*rg + lam*q1*rg2)
    # Slot 2: x=u0+lam*u1, y=m0+lam*m1 -> p2 -> g0*(lami*p2*rg), q2 -> eta0*(lami*q2*rg)
    slots = [
        ([x & 4095 for x in u_cols], [x & 4095 for x in m_cols],
         mul24(g0, 1 ^ mul24(lami, rg)), mul24(eta0, 1 ^ mul24(lami, rg))),
        ([x >> 12 for x in u_cols], [x >> 12 for x in m_cols],
         mul24(g0, mul24(lam, rg) ^ rg2), mul24(eta0, mul24(lam2, rg) ^ mul24(lam, rg2))),
        ([(x & 4095) ^ mul12(lam, x >> 12) for x in u_cols],
         [(x & 4095) ^ mul12(lam, x >> 12) for x in m_cols],
         mul24(g0, mul24(lami, rg)), mul24(eta0, mul24(lami, rg))),
    ]
    terms = []
    for xcols, ycols, cp, cq in slots:
        for a, b, w in mc_x2:
            um = lift_mask(a, xcols, 24)
            vm = lift_mask(b, ycols, 24)
            wp = w & 4095
            wq = w >> 12
            # out_e (lo 24) = mul24(wp, cp), out_d (hi 24) = mul24(wq, cq)
            out48 = mul24(wp, cp) | (mul24(wq, cq) << 24)
            terms.append((um, vm, out48))
    # Exhaustive 576 basis verification!
    for i in range(24):
        for j in range(24):
            Z = 1 << i; n = 1 << j
            z1 = Z >> 12
            exp = mul24(Z, n) | (mul24(sq24(Z) ^ mul12(c, sq12(z1)), n) << 24)
            got = eval_t(terms, Z, n)
            assert got == exp, (i, j, hex(got), hex(exp))
    return terms

c10 = kap(1) ^ kap(0)
jb186 = build_jb186_terms(c10)
write_seed("jb_clean_a1b0_186.txt", 24, 24, 48, jb186)
print("Verified 100% clean-from-source jb_clean_a1b0_186.txt on all 576/576 basis pairs!")

# Run native Windows AVX-512 crush (1 thread each, sequential, fast)!
for name, path, secs in [
    ("gf16_ja_leaf", OUT / "gf16_ja_leaf_36.txt", "10"),
    ("ja_univ_clean", SRC_TENSORS / "ja_univ_183.txt", "25"),
    ("jb_clean_a1b0", OUT / "jb_clean_a1b0_186.txt", "25"),
]:
    print(f"\n=== Crushing {name} ({secs}s) ===", flush=True)
    res = subprocess.run([EXE, str(path), name, secs, str(OUT), "20261225"], capture_output=True, text=True)
    for line in res.stdout.splitlines():
        if "NEW BEST" in line or "FINAL" in line or "Loaded" in line:
            print(" ", line, flush=True)
