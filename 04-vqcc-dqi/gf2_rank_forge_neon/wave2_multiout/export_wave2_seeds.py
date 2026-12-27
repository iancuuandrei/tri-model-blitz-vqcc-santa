"""Export and independently verify ALL high-frequency DQI multi-output tensor seeds for Wave 2."""
import json, sys
from pathlib import Path

OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\seeds")
OUT.mkdir(parents=True, exist_ok=True)

MOD12 = 0x1053
MOD6  = 0x43
MOD3  = 0xB
MOD4  = 0x13

def par(x: int) -> int:
    return x.bit_count() & 1

def gf_mul(a: int, b: int, n: int, mod: int) -> int:
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> n: a ^= mod
    return r

def gf_pow(a: int, e: int, n: int, mod: int) -> int:
    r = 1
    while e:
        if e & 1: r = gf_mul(r, a, n, mod)
        a = gf_mul(a, a, n, mod); e >>= 1
    return r

def fmul(a: int, b: int) -> int:
    return gf_mul(a, b, 12, MOD12)

def fsq(a: int) -> int:
    return fmul(a, a)

def fsqrt(a: int) -> int:
    return gf_pow(a, 1 << 11, 12, MOD12)

def kmul(x: int, y: int) -> int:
    a0, a1, b0, b1 = x & 4095, x >> 12, y & 4095, y >> 12
    hh = fmul(a1, b1)
    return (fmul(a0, b0) ^ fmul(hh, 2048)) | ((fmul(a0, b1) ^ fmul(a1, b0) ^ hh) << 12)

def ksqrt(x: int) -> int:
    for _ in range(23): x = kmul(x, x)
    return x

def solve_gf2_rows(rows, outputs, nterms):
    piv = {}
    for row, out in zip(rows, outputs):
        while row:
            p = row.bit_length() - 1
            if p not in piv:
                piv[p] = (row, out)
                break
            a, b = piv[p]
            row ^= a; out ^= b
        if not row and out:
            return None
    res = [0] * nterms
    for p in sorted(piv):
        row, out = piv[p]
        rem = row ^ (1 << p)
        while rem:
            j = (rem & -rem).bit_length() - 1
            out ^= res[j]
            rem ^= (1 << j)
        res[p] = out
    for row, out in zip(rows, outputs):
        acc = 0; rem = row
        while rem:
            j = (rem & -rem).bit_length() - 1
            acc ^= res[j]
            rem ^= (1 << j)
        assert acc == out
    return res

def verify_and_save(name: str, nu: int, nv: int, nw: int, terms, fn):
    # Verify ALL nu*nv basis pairs
    for i in range(nu):
        for j in range(nv):
            got = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1):
                    got ^= w
            exp = fn(1 << i, 1 << j)
            assert got == exp, f"{name} FAIL at ({i},{j}): got={hex(got)} exp={hex(exp)}"
    path = OUT / f"{name}.txt"
    with path.open("w") as f:
        f.write(f"{nu} {nv} {nw} {len(terms)}\n")
        for u, v, w in terms:
            f.write(f"{u:x} {v:x} {w:x}\n")
    print(f"[EXPORTED & VERIFIED {nu*nv}/{nu*nv} basis] {name}: ({nu}x{nv}->{nw}) R={len(terms)} -> {path.name}", flush=True)

# 1. GF(2^12) Frobenius pair (x*y, x*y^2) at R=67 (9 GF(8) pts + jet + Bartoli-Zini-Zullo 7-term GF8 pair)
def export_xy_xy2_67():
    # Build GF(8) inside GF(2^12)
    gen = gf_pow(2, 4095 // 7, 12, MOD12)
    g = next(gf_pow(gen, i, 12, MOD12) for i in range(1, 8)
             if gf_pow(gf_pow(gen, i, 12, MOD12), 3, 12, MOD12) ^ gf_pow(gen, i, 12, MOD12) ^ 1 == 0)
    k = [fmul(gf_pow(g, i, 12, MOD12), gf_pow(2, j, 12, MOD12)) for j in range(4) for i in range(3)]
    def embed(x):
        r = 0
        for i in range(12):
            if (x >> i) & 1: r ^= k[i]
        return r
    binary = {embed(i): i for i in range(4096)}
    assert len(binary) == 4096
    co = [binary[1 << i] for i in range(12)]

    # 6-term GF(8) symmetric forms
    s_mul = lambda a, b: gf_mul(a, b, 3, MOD3)
    s_sq  = lambda a: s_mul(a, a)
    singles = None
    for skip in (7, 1, 2, 3, 4, 5, 6):
        masks = [x for x in range(1, 8) if x != skip]
        rows = [sum((((a >> i) & 1) & ((a >> j) & 1)) << idx for idx, a in enumerate(masks)) for i in range(3) for j in range(3)]
        rhs = [s_mul(1 << i, 1 << j) for i in range(3) for j in range(3)]
        if solve_gf2_rows(rows, rhs, 6) is not None:
            singles = masks; break
    assert singles is not None

    # 7-term GF(8) (a*b, a*b^2) forms (Bartoli-Zini-Zullo Table 1)
    PAIRS = ((2, 0), (3, 5), (1, 2), (0, 4), (6, 6), (5, 1), (4, 3))
    def tr3(x): return x ^ s_sq(x) ^ s_sq(s_sq(x))
    def mask3(x): return sum(tr3(s_mul(x, 1 << i)) << i for i in range(3))
    pp = [(mask3(gf_pow(2, i, 3, MOD3)), mask3(gf_pow(2, j, 3, MOD3))) for i, j in PAIRS]

    def ev(cval, p, op):
        cs = [(cval >> (3 * j)) & 7 for j in range(4)]
        if op == 'deriv': cs = [cs[1], 0, cs[3]]
        c = cs[-1] if p == 8 else 0
        if p != 8:
            for u in cs[::-1]: c = s_mul(c, p) ^ u
        return s_sq(c) if op == 'sq' else c
    def pull(m, p, op):
        return sum((((m & ev(v, p, op)).bit_count() & 1) << i) for i, v in enumerate(co))

    common = (0, 1, 2, 3, 4, 5, 8); single_pts = (6, 7); jet = 0
    fs = []
    for p in common:
        fs += [(pull(a, p, ''), pull(b, p, '')) for a, b in pp]
    for p in single_pts:
        fs += [(pull(a, p, ''), pull(a, p, 'sq')) for a in singles]
    fs += [(pull(a, jet, 'deriv'), pull(a, jet, 'sq')) for a in singles]
    assert len(fs) == 67

    rows = [sum((((a >> i) & 1) & ((b >> j) & 1)) << idx for idx, (a, b) in enumerate(fs)) for i in range(12) for j in range(12)]
    rhs = [fmul(1 << i, 1 << j) | (fmul(1 << i, fsq(1 << j)) << 12) for i in range(12) for j in range(12)]
    out_w = solve_gf2_rows(rows, rhs, len(fs))
    assert out_w is not None
    terms = [(a, b, w) for (a, b), w in zip(fs, out_w) if w]
    verify_and_save("xy_xy2_67T", 12, 12, 24, terms, lambda x, y: fmul(x, y) | (fmul(x, fsq(y)) << 12))

    # Also export (x*y, x*y^4) and (x*y, x*y^8) connected seeds (R=84 from a2_crt00)
    a2_path = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_bilinear_rank\seeds\a2_crt00.txt")
    t42 = [tuple(int(tok, 16) for tok in ln.split()) for ln in a2_path.read_text().splitlines()[1:] if ln.strip()]
    assert len(t42) == 42
    for exp_k, shift in [(4, 2), (8, 3), (32, 5)]:
        def fpow_k(y, sh=shift):
            r = y
            for _ in range(sh): r = fsq(r)
            return r
        # Transform v mask: par(v' & y) = par(v & y^{2^sh})
        t_pair = [(u, v, w) for u, v, w in t42] + [
            (u, sum(par(v & fpow_k(1 << j)) << j for j in range(12)), w << 12)
            for u, v, w in t42
        ]
        verify_and_save(f"xy_xy{exp_k}_84T", 12, 12, 24, t_pair, lambda x, y, fp=fpow_k: fmul(x, y) | (fmul(x, fp(y)) << 12))

    # Also export CONNECTED shared-operand scal12_k2 (84T) and scal12_k3 (126T) — SAME u-masks across copies!
    t_s2 = [(u, v << (12 * c), w << (12 * c)) for c in range(2) for u, v, w in t42]
    verify_and_save("scal12_k2_84T", 12, 24, 24, t_s2, lambda a, xy: fmul(a, xy & 4095) | (fmul(a, xy >> 12) << 12))
    t_s3 = [(u, v << (12 * c), w << (12 * c)) for c in range(3) for u, v, w in t42]
    verify_and_save("scal12_k3_126T", 12, 36, 36, t_s3, lambda a, xyz: fmul(a, xyz & 4095) | (fmul(a, (xyz >> 12) & 4095) << 12) | (fmul(a, xyz >> 24) << 24))

# 2. GF(2^6) CONNECTED shared-operand scal6_k2 (30T), scal6_k3 (45T), scal6_k4 (60T) from verified 15-T mul6!
def export_scal6():
    # Load verified 15-T GF(2^6) multiplier from Wave 1 receipts or construct cleanly via GF(4^3) 5-pt interpolation
    # Quick exact 15-T GF(2^6) over MOD6=0x43 via GF(4) basis {1, w} (w^2+w+1=0) and 5 GF(4) pts (0,1,w,w^2,inf):
    w4 = next(x for x in range(2, 64) if gf_mul(x, x, 6, MOD6) ^ x ^ 1 == 0)
    # Find alpha in GF(64) with {1, w4, a, a*w4, a^2, a^2*w4} basis
    a_el = 2
    cols = [1, w4, a_el, gf_mul(a_el, w4, 6, MOD6), gf_mul(a_el, a_el, 6, MOD6), gf_mul(gf_mul(a_el, a_el, 6, MOD6), w4, 6, MOD6)]
    # Invert cols
    mat = [sum(((cols[c] >> r) & 1) << c for c in range(6)) | (1 << (6 + r)) for r in range(6)]
    for c in range(6):
        p = next(i for i in range(c, 6) if (mat[i] >> c) & 1)
        mat[c], mat[p] = mat[p], mat[c]
        for i in range(6):
            if i != c and ((mat[i] >> c) & 1): mat[i] ^= mat[c]
    inv = [sum((((mat[c] >> (6 + j)) & 1) << c) for c in range(6)) for j in range(6)]
    M4 = [[0,0,0,0],[0,1,2,3],[0,2,3,1],[0,3,1,2]]
    # 5 points over GF(4): 0, 1, 2, 3, inf
    forms = []
    for pt in (0, 1, 2, 3, None):
        vals = []
        for j in range(6):
            co = inv[j]
            c0, c1, c2 = co & 3, (co >> 2) & 3, (co >> 4) & 3
            if pt is None:
                v = c2
            else:
                v = c0 ^ M4[c1][pt] ^ M4[c2][M4[pt][pt]]
            vals.append(v)
        for m4 in (1, 2, 3):  # 3 binary forms per GF(4) point (Karatsuba: b0, b1, b0^b1)
            um = sum((((vals[j] & m4).bit_count() & 1) << j) for j in range(6))
            forms.append((um, um))
    rows = [sum((((a >> i) & 1) & ((b >> j) & 1)) << idx for idx, (a, b) in enumerate(forms)) for i in range(6) for j in range(6)]
    rhs = [gf_mul(1 << i, 1 << j, 6, MOD6) for i in range(6) for j in range(6)]
    out_w = solve_gf2_rows(rows, rhs, 15)
    assert out_w is not None
    t15 = [(a, b, w) for (a, b), w in zip(forms, out_w) if w]
    assert len(t15) == 15
    verify_and_save("mul6_15T", 6, 6, 6, t15, lambda a, b: gf_mul(a, b, 6, MOD6))
    for k in (2, 3, 4):
        tk = [(u, v << (6 * c), w << (6 * c)) for c in range(k) for u, v, w in t15]
        verify_and_save(f"scal6_k{k}_{15*k}T", 6, 6 * k, 6 * k, tk,
                        lambda a, x, kk=k: sum(gf_mul(a, (x >> (6 * c)) & 63, 6, MOD6) << (6 * c) for c in range(kk)))

# 3. Real DQI kernels.json: KMUL (99T), JB (173T), JA[s] (186T)
def export_dqi_kernels():
    kpath = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\acceleratorer-vqcc\src\dqi\qv2_m4\kit\provenance\src\dqi_kern\kernels.json")
    d = json.loads(kpath.read_text())
    kmul_t = [tuple(t) for t in d["KMUL"]["terms"]]
    verify_and_save("kmul24_99T", 24, 24, 24, kmul_t, kmul)
    jb_t = [tuple(t) for t in d["JB"]["terms"]]
    def map_jb(X, n):
        sb = fsqrt(X >> 12)
        return kmul(X, n) | ((fmul(sb, n & 4095) | (fmul(sb, n >> 12) << 12)) << 24)
    verify_and_save("jb_173T", 24, 24, 48, jb_t, map_jb)
    for s in (30, 8, 10, 14, 20, 22):
        ja_t = [tuple(t) for t in d["JA"][str(s)]["terms"]]
        kap = fmul(s, s) ^ s
        def map_ja(X, n, kp=kap):
            a, b = X & 4095, X >> 12
            Y = ksqrt((a ^ fmul(kp, b)) | (b << 12))
            return kmul(X, n) | (kmul(Y, n) << 24)
        verify_and_save(f"ja_s{s}_186T", 24, 24, 48, ja_t, map_ja)

# 4. Terminal jet tensor (153T residual & 252T fused) from terminal_jet_tensor.py
def export_terminal_jet():
    sys.path.insert(0, r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\acceleratorer-vqcc\src\dqi\qv2_m4\kit\repo\runs\20261119T035200Z-dqi-split-finish")
    import terminal_jet_tensor as tjt
    terms153, valuecols, kprod, _ = tjt.geometry()
    # Residual map: (z, y) -> (s*w + a*u) ^ lin(s*u)
    def lin_val(uv):
        r = 0
        for j, c in enumerate(valuecols):
            if (uv >> j) & 1: r ^= c
        return r
    def map_jet153(z, y):
        s, a = z & 0xffffff, z >> 24
        u, w = y & 0xffffff, y >> 24
        return kprod(s, w) ^ kprod(a, u) ^ lin_val(kprod(s, u))
    verify_and_save("terminal_jet_res_153T", 48, 48, 24, terms153, map_jet153)

    # Full fused 252T map: (z, y) -> (s*u, s*w + a*u)
    kpath = Path(r"D:\tri-model-blitz\00-alphaevolve-arena\research\sota_repos\acceleratorer-vqcc\src\dqi\qv2_m4\kit\provenance\src\dqi_kern\kernels.json")
    kmul99 = [tuple(t) for t in json.loads(kpath.read_text())["KMUL"]["terms"]]
    # Notice: for fused output (d = s*u [bits 0..23], e = s*w + a*u [bits 24..47]):
    # Every term (u, v, w) of kmul99 contributes w to d AND lin_val(w) to e!
    fused252 = [(u, v, w | (lin_val(w) << 24)) for u, v, w in kmul99] + [(u, v, w << 24) for u, v, w in terms153]
    def map_jet252(z, y):
        s, a = z & 0xffffff, z >> 24
        u, w = y & 0xffffff, y >> 24
        return kprod(s, u) | ((kprod(s, w) ^ kprod(a, u)) << 24)
    verify_and_save("terminal_jet_fused_252T", 48, 48, 48, fused252, map_jet252)

if __name__ == "__main__":
    export_xy_xy2_67()
    export_scal6()
    export_dqi_kernels()
    export_terminal_jet()
    print("=== ALL WAVE-2 SEEDS EXPORTED & VERIFIED ===", flush=True)
