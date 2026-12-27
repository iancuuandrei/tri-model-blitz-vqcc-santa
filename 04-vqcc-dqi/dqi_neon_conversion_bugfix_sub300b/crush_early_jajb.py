# SPDX-License-Identifier: Apache-2.0
"""Generate clean-room algebraic seeds for early extractor half-steps:
  - ja_univ:  (U, n) -> (U*n, sqrt(U_hi)*n)                 [12 calls, baseline 183 T]
  - jb_xor1:  (Z, n) -> (Z*n, (Z^2 + 6*Z_hi^2)*n)           [6 calls: (1,0),(3,2),(5,4), baseline 198 T]
  - jb_xor6:  (Z, n) -> (Z*n, (Z^2 + 92*Z_hi^2)*n)          [4 calls: (4,2),(5,3), baseline 198 T]
  - jb_xor7:  (Z, n) -> (Z*n, (Z^2 + 90*Z_hi^2)*n)          [4 calls: (4,3),(5,2), baseline 198 T]
Crush each sequentially (1 thread!) with dqi_anneal_crush.exe and exhaustively verify all 576 basis pairs.
"""
import json, subprocess, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE / "tensors"
OUT.mkdir(exist_ok=True)
EXE = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\dqi_anneal_crush.exe"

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

def mul24(a, b):
    a0, a1 = a & 4095, a >> 12
    b0, b1 = b & 4095, b >> 12
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(DELTA, bb)) | ((mul12(a0 ^ a1, b0 ^ b1) ^ aa) << 12)

def sq24(a): return mul24(a, a)

def kap(i):
    t = 2 * i
    return DELTA ^ mul12(t, t) ^ t

def gf4_mul(x, y):
    x0, x1, y0, y1 = x & 1, x >> 1, y & 1, y >> 1
    return ((x0 & y0) ^ (x1 & y1)) | (((x0 & y1) ^ (x1 & y0) ^ (x1 & y1)) << 1)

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

def build_mul12_42():
    w = next(x for x in range(2, 4096) if (mul12(x, x) ^ x ^ 1) == 0)
    for t in range(2, 4096):
        bcols, tp = [], 1
        for _ in range(6):
            bcols += [tp, mul12(w, tp)]
            tp = mul12(tp, t)
        try:
            to_poly = inv_cols(bcols, 12); break
        except ValueError: continue
    def to_p(x):
        c = sum((((to_poly[k] & x).bit_count() & 1) << k) for k in range(12))
        return [(c >> (2 * j)) & 3 for j in range(6)]
    def gf4_pow(x, e):
        r = 1
        for _ in range(e): r = gf4_mul(r, x)
        return r
    def mod_quad(p, q0, q1):
        r = list(p)
        for i in range(len(r) - 1, 1, -1):
            c = r[i]
            if c:
                r[i - 1] ^= gf4_mul(c, q1); r[i - 2] ^= gf4_mul(c, q0); r[i] = 0
        return r[0], r[1]
    quads = [(q0, q1) for q1 in range(4) for q0 in range(1, 4)
             if all((gf4_mul(x, x) ^ gf4_mul(q1, x) ^ q0) != 0 for x in range(4))][:3]
    evs = []
    for p in (0, 1, 2, 3, None):
        f0 = f1 = 0
        for bit in range(12):
            cs = to_p(1 << bit)
            val = cs[5] if p is None else 0
            if p is not None:
                for j in range(6): val ^= gf4_mul(cs[j], gf4_pow(p, j))
            if val & 1: f0 |= 1 << bit
            if val >> 1: f1 |= 1 << bit
        evs.append((f0, f1))
    for q0, q1 in quads:
        for mode in (0, 1, 2):
            f0 = f1 = 0
            for bit in range(12):
                r0, r1 = mod_quad(to_p(1 << bit), q0, q1)
                val = r0 if mode == 0 else (r1 if mode == 1 else (r0 ^ r1))
                if val & 1: f0 |= 1 << bit
                if val >> 1: f1 |= 1 << bit
            evs.append((f0, f1))
    rows, rhs = [], []
    for i in range(12):
        for j in range(12):
            r = 0
            for pidx, (f0, f1) in enumerate(evs):
                ap = ((f0 >> i) & 1) | (((f1 >> i) & 1) << 1)
                bp = ((f0 >> j) & 1) | (((f1 >> j) & 1) << 1)
                ab = gf4_mul(ap, bp)
                if ab & 1: r |= 1 << (2 * pidx)
                if ab >> 1: r |= 1 << (2 * pidx + 1)
            rows.append(r); rhs.append(mul12(1 << i, 1 << j))
    W = solve_gf2(rows, rhs, 28)
    terms = []
    for pidx, (f0, f1) in enumerate(evs):
        f2 = f0 ^ f1; w0, w1 = W[2 * pidx], W[2 * pidx + 1]
        terms += [(f0, f0, w0 ^ w1), (f1, f1, w0), (f2, f2, w1)]
    return terms

def build_mul24_99():
    w16 = next(x for x in range(2, 16) if (gf16_mul(x, x) ^ x ^ 1) == 0)
    B16 = [1, w16, 2, gf16_mul(w16, 2)]
    def to_gf4p(x):
        for c in range(16):
            v = 0
            for i in range(4):
                if (c >> i) & 1: v ^= B16[i]
            if v == x: return c & 3, c >> 2
    t2 = to_gf4p(gf16_mul(2, 2))
    c16 = [to_gf4p(1 << i) for i in range(4)]
    def fr_gf4p(p0, p1):
        v = 0
        if p0 & 1: v ^= B16[0]
        if p0 & 2: v ^= B16[1]
        if p1 & 1: v ^= B16[2]
        if p1 & 2: v ^= B16[3]
        return v
    G16 = []
    for ef, of in [
        (lambda c: c[0], lambda r: fr_gf4p(r, r)),
        (lambda c: c[1], lambda r: fr_gf4p(gf4_mul(t2[0], r), gf4_mul(t2[1] ^ 1, r))),
        (lambda c: c[0] ^ c[1], lambda r: fr_gf4p(0, r)),
    ]:
        m0 = sum(((ef(c16[i]) & 1) << i) for i in range(4))
        m1 = sum((((ef(c16[i]) >> 1) & 1) << i) for i in range(4))
        G16 += [(m0, m0, of(3)), (m1, m1, of(1)), (m0 ^ m1, m0 ^ m1, of(2))]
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
        return [(c >> (4 * j)) & 15 for j in range(6)]
    pts = list(range(11))
    evs = []
    for p in pts:
        fs = [0] * 4
        for bit in range(24):
            cs = to_p16(1 << bit)
            val = 0
            for j in range(6): val ^= gf16_mul(cs[j], gf16_pow(p, j))
            for k in range(4):
                if (val >> k) & 1: fs[k] |= 1 << bit
        evs.append(fs)
    obs, out_vals = [], []
    for j in range(11):
        for k, v in enumerate(small):
            val16 = 1 << k; mask44 = 0
            for pidx, p in enumerate(pts):
                mask44 |= gf16_mul(val16, gf16_pow(p, j)) << (4 * pidx)
            obs.append(mask44); out_vals.append(mul24(v, pws[j]))
    W = solve_gf2(obs, out_vals, 44)
    terms = []
    for pidx, fs in enumerate(evs):
        for l, r, ww in G16:
            u = v = out = 0
            for k in range(4):
                if (l >> k) & 1: u ^= fs[k]
                if (r >> k) & 1: v ^= fs[k]
                if (ww >> k) & 1: out ^= W[4 * pidx + k]
            terms.append((u, v, out))
    return terms

def lift_mask(m, fn, nbits):
    return sum((((fn(1 << i) & m).bit_count() & 1) << i) for i in range(nbits))

def write_seed(path, na, nb, nc, terms):
    lines = [f"{na} {nb} {nc} {len(terms)}"] + [f"{u:x} {v:x} {w:x}" for u, v, w in terms]
    path.write_text("\n".join(lines) + "\n")

def load_terms(path):
    lines = [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]
    na, nb, nc, R = map(int, lines[0].split())
    terms = [tuple(int(x, 16) for x in ln.split()) for ln in lines[1:]]
    assert len(terms) == R
    return na, nb, nc, terms

def verify_576(terms, expected_fn):
    for i in range(24):
        for j in range(24):
            acc = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1): acc ^= w
            exp = expected_fn(1 << i, 1 << j)
            assert acc == exp, f"Mismatch at ({i}, {j}): got {acc:#x} != exp {exp:#x}"

M12 = build_mul12_42()
M24 = build_mul24_99()
print(f"Built clean-room seeds: M12={len(M12)}, M24={len(M24)}", flush=True)

# Note: For JB we can ALSO build a 219-T or 198-T seed, AND try 177-T (Z*n, Z^2*n) + c*Z_hi^2*n!
# Wait: Z^2 + c*Z_hi^2 = Z^2 + (c*z1^2, 0), and (c*z1^2)*n is ONLY 2*42 = 84 T, so 177+84=261 (worse than 198).
# Let's crush from clean 183-T JA and 198-T JB!
# Wait: also verify kap(a)^kap(b) for all 7 pairs:
for a, b in [(1,0),(3,2),(5,4),(4,2),(5,3),(4,3),(5,2)]:
    print(f"  (a={a}, b={b}): a^b={a^b}, kap(a)^kap(b)={kap(a)^kap(b)}")

jobs = []

# JA_univ: (U, n) -> (U*n, sqrt(U_hi)*n)
ja_terms = [(u, v, w) for u, v, w in M24]
ja_terms += [(lift_mask(u, sqrt12, 12) << 12, v, w << 24) for u, v, w in M12]
ja_terms += [(lift_mask(u, sqrt12, 12) << 12, v << 12, w << 36) for u, v, w in M12]
def ja_exp(U, n):
    d = mul24(U, n)
    s = sqrt12(U >> 12)
    e = mul12(s, n & 4095) | (mul12(s, n >> 12) << 12)
    return d | (e << 24)
verify_576(ja_terms, ja_exp)
p_ja = OUT / "seed_ja_univ_183.txt"
write_seed(p_ja, 24, 24, 48, ja_terms)
jobs.append(("ja_univ", p_ja, ja_exp, 183, 45))

# JB_xor1 (c=6), JB_xor6 (c=92), JB_xor7 (c=90):
# Input Z = (sqrt c0 + g0 sqrt c1) + sqrt(c1)*theta, n in K.
# Output lo = Z * n (= e), Output hi = (Z^2 + c * Z_hi^2) * n (= d)!
for tag, cval in [("jb_xor1", 6), ("jb_xor6", 92), ("jb_xor7", 90)]:
    def make_fn(cv):
        def fn_jb(z):
            z1 = z >> 12
            return sq24(z) ^ mul12(cv, mul12(z1, z1))
        def exp_jb(z, n):
            e = mul24(z, n)
            d = mul24(fn_jb(z), n)
            return e | (d << 24)
        return fn_jb, exp_jb
    fn_jb, exp_jb = make_fn(cval)
    jb_terms = [(u, v, w) for u, v, w in M24]
    jb_terms += [(lift_mask(u, fn_jb, 24), v, w << 24) for u, v, w in M24]
    verify_576(jb_terms, exp_jb)
    p_jb = OUT / f"seed_{tag}_198.txt"
    write_seed(p_jb, 24, 24, 48, jb_terms)
    jobs.append((tag, p_jb, exp_jb, 198, 45))

summary = {}
for name, seed_path, exp_fn, base_r, secs in jobs:
    t0 = time.monotonic()
    print(f"\n=== Crushing {name} (seed R={base_r}, {secs}s) ===", flush=True)
    res = subprocess.run([EXE, str(seed_path), name, str(secs), str(OUT), "202612"], capture_output=True, text=True)
    for ln in res.stdout.splitlines():
        if "NEW BEST" in ln or "FINAL" in ln:
            print(" ", ln, flush=True)
    cands = sorted(OUT.glob(f"best_{name}_R*.txt"), key=lambda p: int(p.stem.split("_R")[-1]))
    if cands:
        best_p = cands[0]
        _, _, _, terms = load_terms(best_p)
        verify_576(terms, exp_fn)
        best_r = len(terms)
        print(f"  [VERIFIED 576/576] {name}: {base_r} -> {best_r} T (saved {base_r - best_r} T/call) [{best_p.name}] in {time.monotonic()-t0:.1f}s", flush=True)
        summary[name] = dict(base=base_r, best=best_r, saved_per_call=base_r - best_r, file=best_p.name)
    else:
        print(f"  [NO REDUCTION] {name} stayed at {base_r} T", flush=True)
        summary[name] = dict(base=base_r, best=base_r, saved_per_call=0, file=seed_path.name)

(OUT / "crush_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
print("\nSUMMARY:", json.dumps(summary, indent=2), flush=True)
