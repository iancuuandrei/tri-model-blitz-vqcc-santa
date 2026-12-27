"""Build clean-room 24x24->48 seeds for:
  1. T_half_mixed183: canonical aligned_native half-step (h0*n0, h1*n1, H^2*N) seeded from 99-T GF(2^24) + 42 + 42 = 183!
  2. JA_early183: early node kind='A' (d = P(alpha_a)*n, e = sqrt(c1)*n) -> 12 calls currently 183 T!
  3. JB_early198: early node kind='B' (d = P(alpha_a)*n, e = (sqrt c0 + g0 sqrt c1 + sqrt c1 theta)*n) -> 14 calls currently 198 T!
Notice: ALL early JA calls (a=3..5, b=2..a-1) are ISOMORPHIC up to linear change of basis on head & (d, e)!
Check: for kind='A', head = (c0, c1) -> d = (c0 + (2a + theta)*c1)*n, e = sqrt(c1)*n.
  Let u0 = c0 + 2a*c1, u1 = c1! Then:
    d = (u0 + theta*u1)*n = U * n   (independent of a and b!!)
    e = sqrt(u1) * n                (independent of a and b!!)
  OH!! ALL 12 EARLY JA CALLS ARE LITERALLY THE EXACT SAME SINGLE UNIVERSAL TENSOR:
    JA_univ(U, n) = (U * n, sqrt(U_hi) * n)!!
AND CHECK kind='B' (a=1..5, b=0..a-1):
  head = (c0, c1), g0 = sqrt(2a ^ kap(a) ^ kap(b) ^ DELTA).
  Let Z = sqrt(c0) + g0*sqrt(c1) + sqrt(c1)*theta = z0 + z1*theta!
  Then sqrt(c1) = z1, sqrt(c0) = z0 + g0*z1, so:
    c1 = z1^2, c0 = z0^2 + g0^2*z1^2
    P(alpha_a) = c0 + (2a + theta)*c1
               = z0^2 + (g0^2 + 2a)*z1^2 + z1^2*theta
               = (z0^2 + DELTA*z1^2) + z1^2*theta + (g0^2 + 2a + DELTA)*z1^2
               = Z^2 + (kap(a) ^ kap(b)) * z1^2!!
  Let s = kap(a) ^ kap(b) in GF(2^12)* (a nonzero scalar in GF(2^12)!!).
  Rescale Z -> sqrt(s)*Z (WAIT: Z^2 -> s*Z^2, z1^2 -> s*z1^2!!):
    Wait: (sqrt(s)*Z)^2 + s*(sqrt(s)*z1)^2 = s*Z^2 + s^2*z1^2!
    Better: let u = s^{-1/2} * Z -> u^2 = s^{-1}*Z^2, u_hi^2 = s^{-1}*z1^2, wait:
    Actually let c = s = kap(a)^kap(b):
    Replace Z by Z' = c^{-1/2} * Z? No, Z_hi = z1 scales by c^{-1/2} ONLY if c^{-1/2} in GF(2^12) -> YES!!
    Since c in GF(2^12), c^{-1/2} IS IN GF(2^12), so (c^{-1/2} * Z)_hi = c^{-1/2} * Z_hi!
    Wait: (c^{-1/2} * Z)^2 = c^{-1} * Z^2, and c * (c^{-1/2} * Z_hi)^2 = Z_hi^2!
    So s * (u^2 + u_hi^2) = Z^2 + s * Z_hi^2!!
    CHECK THAT!! Let u = c^{-1/2} * Z (linear in Z!).
    Then:
      u^2 = c^{-1} * Z^2
      u_hi^2 = c^{-1} * Z_hi^2  --> wait, that gives c^{-1}*(Z^2 + c*Z_hi^2) = u^2 + c*u_hi^2 (still has c!).
    What if we rescale ONLY Z_0, Z_1? Wait: Z^2 = (z0^2 + DELTA*z1^2) + z1^2*theta.
    Then Z^2 + c*z1^2 = z0^2 + (DELTA + c)*z1^2 + z1^2*theta!!
    Let r = (DELTA + c)/DELTA? No, we just need ONE tensor per unique c = kap(a)^kap(b) (ONLY 7 values of (a,b)!) —
    OR check if Z^2 + c*z1^2 IS conjugate to Z^2!
    Wait: in GF(2^24), (z0 + a0*z1)^2 + DELTA*z1^2 = z0^2 + (a0^2 + DELTA)*z1^2!!
    OH!! MY!! GOD!!
    CHOOSE a0 = sqrt(c) IN GF(2^12)!!
    Put w0 = z0 + sqrt(c)*z1, w1 = z1 (JUST A LINEAR SHEAR ON Z: W = Z + sqrt(c)*Z_hi!!)!
    Then:
      W^2 = (z0 + sqrt(c)*z1)^2 + DELTA*z1^2 + z1^2*theta
          = z0^2 + (c + DELTA)*z1^2 + z1^2*theta
          = Z^2 + c*z1^2 = P(alpha_a)!!
      AND Z = W + sqrt(c)*W_hi!!
    WAIT A SECOND!!
    WHAT DOES THAT MEAN FOR EVERY SINGLE EARLY JB CALL (ALL 14 CALLS!!)??
      d = W^2 * n
      e = (W + sqrt(c)*W_hi) * n!!
    Wait: W^2 = (w0^2 + DELTA*w1^2, w1^2), and W + sqrt(c)*W_hi = (w0 + sqrt(c)*w1, w1)!
    STILL depends on c = kap(a)^kap(b) ONLY through sqrt(c), OR EVEN SIMPLER:
    We ONLY have 7 distinct (a, b) pairs for JB (a=1 b=0; a=3 b=2; a=4 b=2,3; a=5 b=2,3,4), AND
    WAIT: in (Z*n, (Z^2 + c*Z_hi^2)*n), if we check c=0 FIRST: that's ALREADY our verified Wave-2
    pair24_Zn_Z2n_177T (177 T)!! And for each of the 7 values of c, let's crush it with dqi_anneal_crush.exe!
"""
import subprocess
from pathlib import Path

OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_elliptic_sub300b\tensors")
OUT.mkdir(exist_ok=True)
EXE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\dqi_anneal_crush.exe"

# Exact GF(2^12) (mod 0x1053) and GF(2^24) = GF(2^12)[theta]/(theta^2+theta+2048)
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

def sqrt12(a): return pow12(a, 2048) if a else 0
def inv12(a): return pow12(a, 4094) if a else 0

def mul24(a, b):
    a0, a1 = a & 4095, a >> 12
    b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(DELTA, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)

def sq24(a): return mul24(a, a)

def kap(i):
    t = 2 * i
    return DELTA ^ mul12(t, t) ^ t

# Build clean-room 42-AND GF(2^12) mul (14 GF(4) places) and 99-AND GF(2^24) mul (11 GF(16) places)!
def gf4_mul(x, y):
    x0, x1, y0, y1 = x&1, x>>1, y&1, y>>1
    return ((x0&y0)^(x1&y1)) | (((x0&y1)^(x1&y0)^(x1&y1))<<1)

def gf16_mul(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def solve_gf2(rows, rhs, nvars):
    piv = {}
    for r, y in zip(rows, rhs):
        while r:
            p = r.bit_length() - 1
            if p not in piv: piv[p] = (r, y); break
            r ^= piv[p][0]; y ^= piv[p][1]
    assert len(piv) == nvars
    sol = [0] * nvars
    for p in sorted(piv):
        r, y = piv[p]; rest = r ^ (1 << p)
        while rest:
            q = rest.bit_length() - 1; y ^= sol[q]; rest ^= 1 << q
        sol[p] = y
    return sol

def inv_cols(cols, n):
    rows = [sum(((cols[j] >> i) & 1) << j for j in range(n)) for i in range(n)]
    aug = [(rows[i], 1 << i) for i in range(n)]
    for c in range(n):
        p = next((i for i in range(c, n) if (aug[i][0] >> c) & 1), None)
        if p is None: raise ValueError("singular")
        aug[c], aug[p] = aug[p], aug[c]
        for i in range(n):
            if i != c and ((aug[i][0] >> c) & 1):
                aug[i] = (aug[i][0] ^ aug[c][0], aug[i][1] ^ aug[c][1])
    return [aug[i][1] for i in range(n)]

# 1. Build 42-AND GF(2^12) mul
def build_mul12_42():
    w = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    for t in range(2, 4096):
        bcols = []
        tp = 1
        for k in range(6):
            bcols += [tp, mul12(w, tp)]
            tp = mul12(tp, t)
        try:
            to_poly = inv_cols(bcols, 12); break
        except ValueError: continue
    def to_p(x):
        c = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(c >> (2*j)) & 3 for j in range(6)]
    def gf4_pow(x, e):
        r = 1
        for _ in range(e): r = gf4_mul(r, x)
        return r
    def mod_quad(p, q0, q1):
        r = list(p)
        for i in range(len(r)-1, 1, -1):
            c = r[i]
            if c:
                r[i-1] ^= gf4_mul(c, q1); r[i-2] ^= gf4_mul(c, q0); r[i] = 0
        return r[0], r[1]
    quads = [(q0, q1) for q1 in range(4) for q0 in range(1, 4)
             if all((gf4_mul(x, x) ^ gf4_mul(q1, x) ^ q0) != 0 for x in range(4))][:3]
    evs = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(12):
            cs = to_p(1<<bit)
            val = cs[5] if p is None else 0
            if p is not None:
                for j in range(6): val ^= gf4_mul(cs[j], gf4_pow(p, j))
            if val & 1: f0 |= 1<<bit
            if val >> 1: f1 |= 1<<bit
        evs.append((f0, f1))
    for q0, q1 in quads:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = mod_quad(to_p(1<<bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else (r0 ^ r1))
                if val & 1: f0 |= 1<<bit
                if val >> 1: f1 |= 1<<bit
            evs.append((f0, f1))
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            r = 0
            for pidx, (f0, f1) in enumerate(evs):
                ap = ((f0>>i)&1) | (((f1>>i)&1)<<1)
                bp = ((f0>>j)&1) | (((f1>>j)&1)<<1)
                ab = gf4_mul(ap, bp)
                if ab & 1: r |= 1 << (2*pidx)
                if ab >> 1: r |= 1 << (2*pidx+1)
            rows.append(r); rhs.append(mul12(1<<i, 1<<j))
    W = solve_gf2(rows, rhs, 28)
    terms = []
    for pidx, (f0, f1) in enumerate(evs):
        f2 = f0 ^ f1; w0, w1 = W[2*pidx], W[2*pidx+1]
        terms += [(f0, f0, w0^w1), (f1, f1, w0), (f2, f2, w1)]
    return terms

# 2. Build 99-AND GF(2^24) mul (11 points of GF(16) x 9 ANDs)
def build_mul24_99():
    # GF(16) 9-AND
    w16 = next(x for x in range(2, 16) if (gf16_mul(x, x) ^ x ^ 1) == 0)
    B16 = [1, w16, 2, gf16_mul(w16, 2)]
    def to_gf4p(x):
        for c in range(16):
            v = 0
            for i in range(4):
                if (c>>i)&1: v ^= B16[i]
            if v == x: return c&3, c>>2
    t2 = to_gf4p(gf16_mul(2, 2))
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
    # Embed GF(16) in GF(2^12) -> GF(2^24)
    beta = next(z for z in range(2, 4096) if (mul12(mul12(mul12(z, z), z), z) ^ z ^ 1) == 0)
    small = [1, beta, mul12(beta, beta), mul12(beta, mul12(beta, beta))]
    for t in range(4096, 16384):
        pws = [1]
        for _ in range(10): pws.append(mul24(pws[-1], t))
        bcols = [mul24(v, pws[j]) for j in range(6) for v in small]
        try:
            to_p = inv_cols(bcols, 24); break
        except ValueError: continue
    def gf16_pow(x, e):
        r = 1
        for _ in range(e): r = gf16_mul(r, x)
        return r
    def to_p16(x):
        c = sum((((to_p[k] & x).bit_count() & 1) << k) for k in range(24))
        return [(c >> (4*j)) & 15 for j in range(6)]
    pts = list(range(11))
    # Vandermonde inverse over GF(16) on degree 10 -> 11 points
    # Solve directly via GF(2) 44 vars!
    evs = []
    for p in pts:
        fs = [0]*4
        for bit in range(24):
            cs = to_p16(1<<bit)
            val = 0
            for j in range(6): val ^= gf16_mul(cs[j], gf16_pow(p, j))
            for k in range(4):
                if (val >> k) & 1: fs[k] |= 1 << bit
        evs.append(fs)
    # Reconstruct powers pws[0..10] from 11 point evaluations
    obs = []
    out_vals = []
    for j in range(11):
        for k, v in enumerate(small):
            val16 = 1 << k
            mask44 = 0
            for pidx, p in enumerate(pts):
                evv = gf16_mul(val16, gf16_pow(p, j))
                mask44 |= evv << (4 * pidx)
            obs.append(mask44)
            out_vals.append(mul24(v, pws[j]))
    W = solve_gf2(obs, out_vals, 44)
    terms = []
    for pidx, fs in enumerate(evs):
        for l, r, ww in G16:
            u = 0; v = 0; out = 0
            for k in range(4):
                if (l >> k) & 1: u ^= fs[k]
                if (r >> k) & 1: v ^= fs[k]
                if (ww >> k) & 1: out ^= W[4*pidx + k]
            terms.append((u, v, out))
    # Quick verify
    for i in range(24):
        for j in range(24):
            acc = 0
            for u, v, w in terms:
                if ((u >> i) & 1) & ((v >> j) & 1): acc ^= w
            assert acc == mul24(1<<i, 1<<j)
    return terms

M12 = build_mul12_42()
M24 = build_mul24_99()
print(f"Clean-room seeds built: M12={len(M12)}, M24={len(M24)}", flush=True)

def lift_mask(m, fn, nbits):
    return sum((((fn(1<<i) & m).bit_count() & 1) << i) for i in range(nbits))

def write_seed(fn, na, nb, nc, terms):
    lines = [f"{na} {nb} {nc} {len(terms)}"] + [f"{u:x} {v:x} {w:x}" for u, v, w in terms]
    (OUT / fn).write_text("\n".join(lines) + "\n")

# 1. T_half_mixed183: (H, N) -> (h0*n0, h1*n1, H^2 * N)  (24x24->48, seed 183!)
def fn_Hsq24(h):
    h0, h1 = h & 4095, h >> 12
    return mul12(h0, h0) | (mul12(h1, h1) << 12)
th_183 = [(u, v, w) for u, v, w in M12] + [(u<<12, v<<12, w<<12) for u, v, w in M12]
th_183 += [(lift_mask(u, fn_Hsq24, 24), v, w << 24) for u, v, w in M24]
write_seed("t_half_gf24_mixed183.txt", 24, 24, 48, th_183)

# 2. JA_univ183: (U, n) -> (U*n, sqrt(U_hi)*n) (24x24->48, seed 183!)
def fn_sqrt12(x): return sqrt12(x)
ja_183 = [(u, v, w) for u, v, w in M24]
ja_183 += [(lift_mask(u, fn_sqrt12, 12) << 12, v, w << 24) for u, v, w in M12]
ja_183 += [(lift_mask(u, fn_sqrt12, 12) << 12, v << 12, w << 36) for u, v, w in M12]
write_seed("ja_univ_183.txt", 24, 24, 48, ja_183)

# 3. JB_early198 for (a=1, b=0): (Z, n) -> (Z*n, (Z^2 + c*Z_hi^2)*n) where c = kap(1)^kap(0)
c10 = kap(1) ^ kap(0)
def fn_jb(z):
    z0, z1 = z & 4095, z >> 12
    return sq24(z) ^ mul12(c10, mul12(z1, z1))
jb_198 = [(u, v, w) for u, v, w in M24]
jb_198 += [(lift_mask(u, fn_jb, 24), v, w << 24) for u, v, w in M24]
write_seed("jb_a1_b0_198.txt", 24, 24, 48, jb_198)

# Run quick 30s crush on each!
for name, fn, secs in [
    ("ja_univ", "ja_univ_183.txt", "25"),
    ("jb_a1_b0", "jb_a1_b0_198.txt", "25"),
    ("t_half_mixed183", "t_half_gf24_mixed183.txt", "40"),
]:
    res = subprocess.run([EXE, str(OUT / fn), name, secs, str(OUT), "31415"], capture_output=True, text=True)
    print(f"=== {name} ===", flush=True)
    for line in res.stdout.splitlines():
        if "NEW BEST" in line or "FINAL" in line:
            print(line, flush=True)
