import zipfile, random, json

# 1. Self-contained GF(2^12) (0x1053) and GF(2^24) (delta=2048) matching v8_model.py
def mul12(a, b):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a & 0x1000: a ^= 0x1053
    return r

def pow12(a, e):
    r = 1
    while e:
        if e & 1: r = mul12(r, a)
        a = mul12(a, a); e >>= 1
    return r

inv12 = lambda x: pow12(x, 4094) if x else 0
sqrt12 = lambda x: pow12(x, 2048) if x else 0
DELTA = 2048

def kmul(a, b):
    a0, a1 = a; b0, b1 = b
    aa, bb = mul12(a0, b0), mul12(a1, b1)
    return (aa ^ mul12(DELTA, bb), mul12(a0 ^ a1, b0 ^ b1) ^ aa)

def kadd(a, b): return (a[0] ^ b[0], a[1] ^ b[1])
def kscale(a, s): return (mul12(a[0], s), mul12(a[1], s))
def knorm(a): return mul12(a[0], a[0]) ^ mul12(a[0], a[1]) ^ mul12(DELTA, mul12(a[1], a[1]))
def kinv(a):
    ni = inv12(knorm(a))
    return (mul12(a[0] ^ a[1], ni), mul12(a[1], ni))
def ksqrt(a):
    y1 = sqrt12(a[1])
    return (sqrt12(a[0] ^ mul12(DELTA, mul12(y1, y1))), y1)
def ksq(a): return kmul(a, a)

def alpha(i): return (2 * i, 1)
def kappa(i):
    t = 2 * i
    return DELTA ^ mul12(t, t) ^ t
def head_at(h, i): return (h[0] ^ mul12(2 * i, h[1]), h[1])
def head_coeffs(v, i): return (v[0] ^ mul12(2 * i, v[1]), v[1])

def pmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y: out[i + j] ^= mul12(x, y)
    return out
def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)]
def pderiv(p): return [p[i] if i % 2 else 0 for i in range(1, len(p))]
def pevalK(p, x):
    acc = (0, 0)
    for c in reversed(p): acc = kadd(kmul(acc, x), (c, 0))
    return acc

SLOT_NODE = [0] + [a for a in range(1, 17) for _ in (0, 1)]
qpoly = lambda a: [kappa(a), 1, 1]
U = [1]
for s in range(33): U = pmul(U, qpoly(SLOT_NODE[s]))
U = [0, 0] + U
assert len(U) == 69

# Test carry relation to (N, D) on random error vectors!
rng = random.Random(2026)
checked = 0
rel_stats = {}
for trial in range(20):
    w = 35
    errs = rng.sample(range(1, 4096), w)
    vals = [rng.randrange(1, 4096) for _ in range(w)]
    # Syndromes S[1..70]
    S = [0] * 71
    for r in range(1, 71):
        s = 0
        for loc, val in zip(errs, vals):
            s ^= mul12(val, pow12(loc, r))
        S[r] = s
    G = [0] * 68
    for r in range(1, 69):
        for j in range(69 - r): G[j] ^= mul12(S[r], U[j + r])
    Gd = pderiv(G)
    Yd = {a: (pevalK(G, alpha(a)), pevalK(Gd, alpha(a))) for a in range(17)}
    f1 = f2 = 0
    for j in range(69):
        f1 ^= mul12(U[j], S[j + 1]); f2 ^= mul12(U[j], S[j + 2])
    # Run extractor_old
    P = [None] * 33
    Y0 = Yd[0][0]
    if Y0 == (0, 0): continue
    P[0] = head_coeffs(kinv(Y0), 0)
    c = (1, 0)
    ok = True
    for a in range(1, 17):
        s = 2 * a - 1
        Y, Yp = Yd[a]
        k0 = kappa(0) ^ kappa(a)
        e_geo = kadd(kscale(ksqrt(Yp), sqrt12(k0)), ksqrt(Y))
        n, d, e = kmul(c, Y), c, kmul(c, e_geo)
        gam = ksqrt(kadd(alpha(a), (k0, 0)))
        x0 = kadd((sqrt12(P[0][0]), 0), kscale(gam, sqrt12(P[0][1])))
        e = kadd(e, kmul(x0, n))
        ki = inv12(k0)
        n, d = kscale(kadd(d, kmul(head_at(P[0], a), n)), ki), n
        e = kscale(e, ki)
        for b in range(1, a):
            PA, PB = P[2 * b - 1], P[2 * b]
            kp = kappa(b) ^ kappa(a); ki = inv12(kp)
            e = kadd(e, kscale(n, sqrt12(PA[1])))
            n, d = kscale(kadd(d, kmul(head_at(PA, a), n)), ki), n
            gam = ksqrt(kadd(alpha(a), (kp, 0)))
            xB = kadd((sqrt12(PB[0]), 0), kscale(gam, sqrt12(PB[1])))
            e = kadd(e, kmul(xB, n))
            n, d = kscale(kadd(d, kmul(head_at(PB, a), n)), ki), n
            e = kscale(e, ki)
        if n == (0, 0): ok = False; break
        P[s] = head_coeffs(kmul(d, kinv(n)), a)
        c = n
        e = kadd(e, kscale(c, sqrt12(P[s][1])))
        x = kmul(e, kinv(c))
        P[s + 1] = head_coeffs(ksq(kinv(x)) if x != (0, 0) else (0, 0), a)
    if not ok: continue
    # Now compute true error locator Lambda(x) = prod(1 + loc*x) or prod(x + loc)
    # Also compute synthesis (N, D) from endnode!
    # First check: what is c = carry = n_16 vs Lambda(alpha_16) / G(alpha_16)?
    Lam = [1]
    for loc in errs: Lam = pmul(Lam, [1, loc]) # Lam(1/loc)=0; or [loc, 1]
    Lam2 = [1]
    for loc in errs: Lam2 = pmul(Lam2, [loc, 1]) # Lam2(loc)=0
    # Run passes for endnode
    def fstep(st, h, kap, dq):
        n, d, w = st; hv, hd = h; ki = inv12(kap)
        n1 = mul12(d ^ mul12(hv, n), ki)
        w1 = mul12(w ^ mul12(hd, mul12(n, n)), ki) ^ (mul12(mul12(n1, n), ki) if dq else 0)
        return (n1, n, w1)
    s0 = (G[0], 1, G[1]); si = (f1, 1, f2)
    for k in range(33):
        c0, c1 = P[k]
        s0 = fstep(s0, (c0, c1), kappa(SLOT_NODE[k]), 1)
        si = fstep(si, (c1, c0), 1, 1)
    # P33, P34
    n0, d0, w0 = s0; ni, di, wi = si
    p33 = (mul12(d0, inv12(n0)), mul12(w0, inv12(mul12(n0, n0))))
    p34 = (mul12(di, inv12(ni)), mul12(wi, inv12(mul12(ni, ni))))
    # Synthesis: N_0 = lam * P34, D_0 = lam * (x^2 + P33 * P34)
    lam = c[0] if c[0] else c[1]
    N = [mul12(lam, p34[0]), mul12(lam, p34[1])]
    # Wait: check exact D_0 from v8_model! Actually synthesize with lam=1 first:
    N = [p34[0], p34[1]]
    D = padd([0, 0, 1], pmul([p33[0], p33[1]], [p34[0], p34[1]]))
    for i in range(32, -1, -1):
        X = padd(pmul(qpoly(SLOT_NODE[i]), N), pmul([P[i][0], P[i][1]], D))
        N, D = D, X
    # Scale by lam
    N = [mul12(lam, x) for x in N]
    D = [mul12(lam, x) for x in D]
    # Check if D is proportional to Lam2!
    r_lam = mul12(D[-1], inv12(Lam2[-1])) if Lam2[-1] else 0
    is_lam2 = all(D[j] == mul12(r_lam, Lam2[j]) for j in range(len(Lam2)))
    # Check D(alpha_16), N(alpha_16), D(0), N(0), lc(D), etc. vs c!
    Da16 = pevalK(D, alpha(16))
    Na16 = pevalK(N, alpha(16))
    if checked < 5:
        print(f"trial {trial}: is_Lam2={is_lam2}, D[-1]={D[-1]}, lam={lam}, c={c}")
        print(f"  D(a16)={Da16}, N(a16)={Na16}, ratio D(a16)/c={kmul(Da16, kinv(c))}, N(a16)/c={kmul(Na16, kinv(c))}")
        print(f"  D(0)={D[0]}, N(0)={N[0]}, D[-1]/lam={mul12(D[-1], inv12(lam))}, n0={n0}, ni={ni}, D[-1]*ni={mul12(D[-1], ni)}")
    checked += 1

# Also check hoist5.py in full from source.zip!
src = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
with zipfile.ZipFile(src) as z:
    print("\n=== hoist5.py FULL ===")
    print(z.read("hoist5.py").decode('utf-8', 'replace'))
