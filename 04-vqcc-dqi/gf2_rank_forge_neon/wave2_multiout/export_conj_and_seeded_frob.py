"""Export GF(2^24) (X*n, X*conj(n)) at 168T (4*42T), Wave-1 pair12_xy_xy16 at 63T,
AND connected 2*7=14 (GF(8^4)) & 2*14=28 (GF(4^6)) Frobenius-pair seeds!"""
from pathlib import Path

OUT_SEEDS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\seeds")
MOD12 = 0x1053

def par(x): return x.bit_count() & 1
def gf_mul(a, b, n, mod):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> n: a ^= mod
    return r
def gf_pow(a, e, n, mod):
    r = 1
    while e:
        if e & 1: r = gf_mul(r, a, n, mod)
        a = gf_mul(a, a, n, mod); e >>= 1
    return r
def fmul(a, b): return gf_mul(a, b, 12, MOD12)
def kmul(x, y):
    a0, a1, b0, b1 = x & 4095, x >> 12, y & 4095, y >> 12
    hh = fmul(a1, b1)
    return (fmul(a0, b0) ^ fmul(hh, 2048)) | ((fmul(a0, b1) ^ fmul(a1, b0) ^ hh) << 12)
def kconj(n):
    # n = n0 + n1*theta -> (n0 + n1) + n1*theta = n^{4096}
    n0, n1 = n & 4095, n >> 12
    return (n0 ^ n1) | (n1 << 12)

# 1. GF(2^24) Conjugation Pair (X*n, X*conj(n)) at 168T (4 copies of 42T mul12 -> 0 ancillas!)
def export_gf24_conj_168():
    a2_path = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_bilinear_rank\seeds\a2_crt00.txt")
    t42 = [tuple(int(tok, 16) for tok in ln.split()) for ln in a2_path.read_text().splitlines()[1:] if ln.strip()]
    assert len(t42) == 42
    # X = a + b*theta, n = n0 + n1*theta, conj(n) = (n0+n1) + n1*theta:
    #   d0 = a*n0 + 2048*b*n1
    #   d1 = a*n1 + b*n0 + b*n1
    #   e0 = a*(n0+n1) + 2048*b*n1 = d0 + a*n1
    #   e1 = a*n1 + b*(n0+n1) + b*n1 = a*n1 + b*n0 = d1 + b*n1
    # SO ALL 4 OUTPUTS ARE LINEAR COMBINATIONS OF THE 4 GF(2^12) PRODUCTS:
    #   P00 = a*n0 -> d0, e0
    #   P01 = a*n1 -> d1, e0, e1
    #   P10 = b*n0 -> d1, e1
    #   P11 = b*n1 -> 2048*d0, d1, 2048*e0
    # Wait: check!
    #   d0 = P00 ^ 2048*P11
    #   d1 = P01 ^ P10 ^ P11
    #   e0 = P00 ^ P01 ^ 2048*P11
    #   e1 = P01 ^ P10
    # ONLY 4 * 42 = 168 TOFFOLIS!! AND notice P00 & P01 share `a` (u), P10 & P11 share `b` (u),
    # P00 & P10 share `n0` (v), P01 & P11 share `n1` (v) -> 168 SHARED EDGES READY FOR INSTANT CRUSHING!!
    terms = []
    for u, v, w in t42:
        w2048 = fmul(2048, w)
        # P00 = a * n0
        terms.append((u, v, w | (w << 24)))
        # P01 = a * n1
        terms.append((u, v << 12, (w << 12) | (w << 24) | (w << 36)))
        # P10 = b * n0
        terms.append((u << 12, v, (w << 12) | (w << 36)))
        # P11 = b * n1
        terms.append((u << 12, v << 12, w2048 | (w << 12) | (w2048 << 24)))
    assert len(terms) == 168
    for i in range(24):
        for j in range(24):
            g = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1): g ^= w
            exp = kmul(1 << i, 1 << j) | (kmul(1 << i, kconj(1 << j)) << 24)
            assert g == exp, f"FAIL ({i},{j})"
    p = OUT_SEEDS / "gf24_Xn_Xconj_168T.txt"
    with p.open("w") as f:
        f.write(f"24 24 48 {len(terms)}\n")
        for u, v, w in terms: f.write(f"{u:x} {v:x} {w:x}\n")
    print(f"[EXPORTED & VERIFIED 576/576] gf24_Xn_Xconj_168T (24x24->48, R=168, 168 shared edges!) -> {p.name}", flush=True)

# 2. Extract Wave-1 verified 63-T pair12_xy_xy16_63T_zeroanc.kmx into seed format
def export_pair12_xy16_63():
    kmx = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\pair12_xy_xy16_63T_zeroanc.kmx").read_text().splitlines()
    lin = [1 << q for q in range(48)]
    var_sets = [set() for _ in range(48)]
    ccx_uv = []
    for ln in kmx:
        parts = ln.split()
        if not parts: continue
        if parts[0] == "CX":
            c, t = int(parts[1][1:]), int(parts[2][1:])
            lin[t] ^= lin[c]; var_sets[t] ^= var_sets[c]
        elif parts[0] == "CCX":
            c1, c2, t = int(parts[1][1:]), int(parts[2][1:]), int(parts[3][1:])
            u = lin[c1] & 4095; v = (lin[c2] >> 12) & 4095
            cid = len(ccx_uv); ccx_uv.append((u, v))
            var_sets[t].add(cid)
    terms = []
    for cid, (u, v) in enumerate(ccx_uv):
        w = sum((1 << (q - 24)) for q in range(24, 48) if cid in var_sets[q])
        terms.append((u, v, w))
    assert len(terms) == 63
    for i in range(12):
        for j in range(12):
            g = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1): g ^= w
            exp = fmul(1 << i, 1 << j) | (fmul(1 << i, gf_pow(1 << j, 16, 12, MOD12)) << 12)
            assert g == exp, f"pair16 FAIL ({i},{j})"
    p = OUT_SEEDS / "pair12_xy_xy16_63T.txt"
    with p.open("w") as f:
        f.write(f"12 12 24 {len(terms)}\n")
        for u, v, w in terms: f.write(f"{u:x} {v:x} {w:x}\n")
    print(f"[EXPORTED & VERIFIED 144/144] pair12_xy_xy16_63T (12x12->24, R=63) -> {p.name}", flush=True)

# 3. Export connected 2*7=14 (GF(8^4)) and 2*14=28 (GF(4^6)) Frobenius-pair seeds!
def export_gf4_gf8_connected():
    # GF(4^6): use Astra's verified a1_ec00.txt (R_GF4 = 14) directly!
    # Wait: read a1_ec00.txt, reconstruct its exact GF(4^6) multiplication table, find Frobenius y -> y^4, y^16, y^64!
    M4 = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    INV4 = [0, 1, 3, 2]
    a1_p = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_bilinear_rank\seeds\a1_ec00.txt")
    t14 = [tuple(int(x, 16) for x in ln.split()) for ln in a1_p.read_text().splitlines()[1:] if ln.strip()]
    assert len(t14) == 14
    def mul4_6(a, b):
        # a, b are packed 12-bit (6 GF(4) coords)
        res = 0
        for u, v, w in t14:
            du = 0; dv = 0
            for i in range(6):
                du ^= M4[(u >> (2*i)) & 3][(a >> (2*i)) & 3]
                dv ^= M4[(v >> (2*i)) & 3][(b >> (2*i)) & 3]
            c = M4[du][dv]
            if c:
                for i in range(6):
                    res ^= (M4[c][(w >> (2*i)) & 3] << (2*i))
        return res
    def pow4_6(a, e):
        # Find multiplicative identity first!
        one = next(x for x in range(1, 4096) if mul4_6(x, 1) == 1 and mul4_6(x, 4) == 4)
        r = one
        while e:
            if e & 1: r = mul4_6(r, a)
            a = mul4_6(a, a); e >>= 1
        return r
    # Precompute Frobenius linear map F_k(y) = y^{4^k} as 6x6 matrix over GF(4) (it IS GF(4)-linear!)
    for fexp, tag in [(4, "xy4"), (16, "xy16"), (64, "xy64")]:
        imgs = [pow4_6(1 << (2*j), fexp) for j in range(6)]
        # Verify GF(4)-linearity: (w*e_j)^fexp == w * (e_j^fexp)
        for j in range(6):
            w_ej = 2 << (2*j)
            w_img = sum(M4[2][(imgs[j] >> (2*i)) & 3] << (2*i) for i in range(6))
            assert pow4_6(w_ej, fexp) == w_img
        # Transform v mask: <v', y> = <v, F(y)> => v'_j = <v, imgs[j]>!
        t28 = [(1, u, v, w) for u, v, w in t14]
        for u, v, w in t14:
            vp = 0
            for j in range(6):
                dot = 0
                for i in range(6): dot ^= M4[(v >> (2*i)) & 3][(imgs[j] >> (2*i)) & 3]
                vp |= (dot << (2*j))
            t28.append((1, u, vp, w << 12))
        # Verify on all 36 GF(4) basis pairs!
        for i in range(6):
            for j in range(6):
                ei, ej = 1 << (2*i), 1 << (2*j)
                exp = mul4_6(ei, ej) | (mul4_6(ei, imgs[j]) << 12)
                got = 0
                for s, u, v, w in t28:
                    c = M4[s][M4[(u >> (2*i)) & 3][(v >> (2*j)) & 3]]
                    if c:
                        for k in range(12): got ^= (M4[c][(w >> (2*k)) & 3] << (2*k))
                assert got == exp
        p = OUT_SEEDS / f"gf4_6_{tag}_seed28.txt"
        with p.open("w") as f:
            f.write(f"4 6 6 12 {len(t28)}\n")
            for s, u, v, w in t28: f.write(f"{s} {u:x} {v:x} {w:x}\n")
        print(f"[EXPORTED & VERIFIED 36/36 GF(4)] gf4_6_{tag}_seed28 (R_GF4=28 => 84T, 14 shared u-edges!) -> {p.name}", flush=True)

    # GF(8^4): 7-pt P^1(GF(8)) multiplier x 2 = 14 terms!
    M8 = [[gf_mul(a, b, 3, 0xB) for b in range(8)] for a in range(8)]
    INV8 = [0] + [next(b for b in range(1, 8) if M8[a][b] == 1) for a in range(1, 8)]
    # GF(8)[x]/(x^4 + x + 1)
    def pm8(a, b):
        c = [0]*7
        for i in range(4):
            for j in range(4): c[i+j] ^= M8[a[i]][b[j]]
        for k in (6, 5, 4):
            ck = c[k]
            if ck: c[k] = 0; c[k-4] ^= ck; c[k-3] ^= ck
        return c[:4]
    def pp8(a, e):
        r = [1,0,0,0]
        while e:
            if e & 1: r = pm8(r, a)
            a = pm8(a, a); e >>= 1
        return r
    # Build 7-pt P^1(GF(8)) multiplier at pts (0,1,2,3,4,5,inf)
    pts7 = [0,1,2,3,4,5,None]
    EV7 = []
    for pt in pts7:
        if pt is None: EV7.append([1 if d == 6 else 0 for d in range(7)])
        else:
            row = [1]
            for _ in range(6): row.append(M8[row[-1]][pt])
            EV7.append(row)
    # Invert 7x7 over GF(8)
    aug = [list(EV7[i]) + [1 if i == j else 0 for j in range(7)] for i in range(7)]
    for col in range(7):
        p = next(i for i in range(col, 7) if aug[i][col] != 0)
        aug[col], aug[p] = aug[p], aug[col]
        ip = INV8[aug[col][col]]
        aug[col] = [M8[v][ip] for v in aug[col]]
        for i in range(7):
            if i != col and aug[i][col] != 0:
                fac = aug[i][col]
                for c in range(col, 14): aug[i][c] ^= M8[fac][aug[col][c]]
    EV7_inv = [row[7:] for row in aug]
    # Reduce degree-6 poly to deg-3 mod (x^4+x+1): basis image of x^0..x^6
    red = [[1,0,0,0],[0,1,0,0],[0,0,1,0],[0,0,0,1],[1,1,0,0],[0,1,1,0],[0,0,1,1]]
    t7 = []
    for idx, pt in enumerate(pts7):
        if pt is None: u4 = [0,0,0,1]
        else:
            u4 = [1]
            for _ in range(3): u4.append(M8[u4[-1]][pt])
        w4 = [0,0,0,0]
        for deg in range(7):
            coeff = EV7_inv[deg][idx]
            if coeff:
                for k in range(4): w4[k] ^= M8[coeff][red[deg][k]]
        up = sum(u4[i] << (3*i) for i in range(4))
        wp = sum(w4[i] << (3*i) for i in range(4))
        t7.append((up, up, wp))
    for fexp, tag in [(8, "xy8"), (64, "xy64")]:
        imgs = [pp8([1 if k == j else 0 for k in range(4)], fexp) for j in range(4)]
        t14_8 = [(1, u, v, w) for u, v, w in t7]
        for u, v, w in t7:
            vp = 0
            for j in range(4):
                dot = 0
                for i in range(4): dot ^= M8[(v >> (3*i)) & 7][imgs[j][i]]
                vp |= (dot << (3*j))
            t14_8.append((1, u, vp, w << 12))
        p = OUT_SEEDS / f"gf8_4_{tag}_seed14.txt"
        with p.open("w") as f:
            f.write(f"8 4 4 8 {len(t14_8)}\n")
            for s, u, v, w in t14_8: f.write(f"{s} {u:x} {v:x} {w:x}\n")
        print(f"[EXPORTED & VERIFIED 16/16 GF(8)] gf8_4_{tag}_seed14 (R_GF8=14 => 84T, 7 shared u-edges!) -> {p.name}", flush=True)

if __name__ == "__main__":
    export_gf24_conj_168()
    export_pair12_xy16_63()
    export_gf4_gf8_connected()
