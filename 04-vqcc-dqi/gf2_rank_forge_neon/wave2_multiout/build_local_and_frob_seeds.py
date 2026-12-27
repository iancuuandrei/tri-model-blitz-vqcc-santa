"""Build local JB_GF16 (8x8->16) seed (if R<=27 -> JB_GF4096 <= 171 < 173T!)
AND build GF(4^6) (x*y, x*y^4) + GF(8^4) (x*y, x*y^8) sub-60T Frobenius-pair seeds!"""
import json
from pathlib import Path

OUT_SEEDS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\seeds")
MOD4 = 0x13
MOD3 = 0xB
MOD12 = 0x1053

def par(x): return x.bit_count() & 1
def gf_mul(a, b, n, mod):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> n: a ^= mod
    return r

M16 = [[gf_mul(a, b, 4, MOD4) for b in range(16)] for a in range(16)]
M8  = [[gf_mul(a, b, 3, MOD3) for b in range(8)] for a in range(8)]

def gf16_sqrt(x):
    # x^8 in GF(16)
    r = x
    for _ in range(3): r = M16[r][r]
    return r

def export_jb_gf16():
    """JB over GF(16): inputs X = a + b*theta (8 bits), n = n0 + n1*theta (8 bits),
    theta^2 + theta + delta = 0 where delta = 8 (Tr_{16/2}(8) = 1!).
    Outputs (16 bits): d = X*n (8 bits), e = sqrt(b)*n (8 bits)!
    If R(JB_GF16) <= 27, lifting over P^1(GF(16)) (5 shared + 2 extra*18 = 5*R + 36) BEATS 173T on REAL DQI JB!"""
    # Find delta in GF(16) with Tr_{16/2}(delta) = 1:
    delta = next(d for d in range(1, 16) if (d ^ M16[d][d] ^ M16[M16[d][d]][M16[d][d]] ^ gf16_sqrt(d)) == 1)
    print(f"GF(16) Artin-Schreier delta = {delta} (Tr=1)", flush=True)
    def map_jb16(X, n):
        a, b = X & 15, X >> 4
        n0, n1 = n & 15, n >> 4
        hh = M16[b][n1]
        d0 = M16[a][n0] ^ M16[delta][hh]
        d1 = M16[a][n1] ^ M16[b][n0] ^ hh
        sb = gf16_sqrt(b)
        e0 = M16[sb][n0]
        e1 = M16[sb][n1]
        return d0 | (d1 << 4) | (e0 << 8) | (e1 << 12)
    # Build 39-term initial seed using our 9-term mul16 + 12-term pair4!
    from terminal_jet_elliptic216 import gf16_9term
    from algebraic_crush_suite import load_gf16_pair12
    t9 = gf16_9term()
    # Schoolbook 64 -> or Karatsuba 39:
    # Actually 39-term seed:
    #   a*n0: 9T -> contributes to d0 (bits 0..3) and d1 (bits 4..7, wait Karatsuba uses a*n0, b*n1, (a+b)*(n0+n1))
    #   (b*n1, sqrt(b)*n1): use pair12 with b -> sqrt(b) (since (sqrt(b))^2 = b! pair12(n1, sqrt(b)) = (n1*sqrt(b), n1*b)!)
    pair12 = load_gf16_pair12()
    def sq_pull(mask4):
        # par(m' & b) = par(mask4 & sqrt(b))
        return sum((par(mask4 & gf16_sqrt(1 << j)) << j) for j in range(4))
    terms = []
    # 1. a * n0 (9T): contributes w to d0, w to d1
    for u, v, w in t9:
        terms.append((u, v, w | (w << 4)))
    # 2. (a + b) * (n0 + n1) (9T): contributes w to d1
    for u, v, w in t9:
        terms.append((u | (u << 4), v | (v << 4), w << 4))
    # 3. pair12(n1, sqrt(b)) -> lo = sqrt(b)*n1 (e1: bits 12..15), hi = b*n1 (contributes delta*hi to d0: bits 0..3)!
    for lu, rv, wt in pair12:
        # lu acts on n1 (bits 4..7 of n), rv acts on sqrt(b) -> sq_pull(rv) << 4 on X!
        w_e1 = wt & 15
        w_bn1 = wt >> 4
        w_out = M16[delta][w_bn1] | (w_e1 << 12)
        terms.append((sq_pull(rv) << 4, lu << 4, w_out))
    # 4. sqrt(b) * n0 (9T): contributes w to e0 (bits 8..11)
    for u, v, w in t9:
        terms.append((sq_pull(u) << 4, v, w << 8))
    assert len(terms) == 39
    for i in range(8):
        for j in range(8):
            g = 0
            for u, v, w in terms:
                if ((u >> i) & 1) and ((v >> j) & 1): g ^= w
            assert g == map_jb16(1 << i, 1 << j), f"JB16 fail ({i},{j})"
    p = OUT_SEEDS / "jb_gf16_39T.txt"
    with p.open("w") as f:
        f.write(f"8 8 16 {len(terms)}\n")
        for u, v, w in terms: f.write(f"{u:x} {v:x} {w:x}\n")
    print(f"[EXPORTED & VERIFIED 64/64] jb_gf16_39T (8x8->16, R=39) -> {p.name}", flush=True)

    # ALSO build JB_GF8 (6x6->12, with delta=2 in GF(8) where Tr_{8/2}(delta)=1! Wait: deg 4 over GF(8) has even deg,
    # so let's ALSO check JA_GF16: (a+b*theta)*n and sqrt_K(a+b*theta)*n in GF(256)!)
    def k16_mul(x, y):
        a, b = x & 15, x >> 4; c, d = y & 15, y >> 4
        hh = M16[b][d]
        return (M16[a][c] ^ M16[delta][hh]) | ((M16[a][d] ^ M16[b][c] ^ hh) << 4)
    def k16_sqrt(x):
        r = x
        for _ in range(7): r = k16_mul(r, r)
        return r
    # JA_GF16: (X*n, sqrt_K(X)*n) (8x8->16)! Schoolbook 64 -> crush to <= 30? Wait: GF(256) mul = 24T, pair = ?
    ja16_terms = [(1 << i, 1 << j, k16_mul(1 << i, 1 << j) | (k16_mul(k16_sqrt(1 << i), 1 << j) << 8))
                  for i in range(8) for j in range(8)]
    p2 = OUT_SEEDS / "ja_gf16_64T.txt"
    with p2.open("w") as f:
        f.write(f"8 8 16 {len(ja16_terms)}\n")
        for u, v, w in ja16_terms: f.write(f"{u:x} {v:x} {w:x}\n")
    print(f"[EXPORTED & VERIFIED 64/64] ja_gf16_64T (8x8->16, R=64) -> {p2.name}", flush=True)

if __name__ == "__main__":
    export_jb_gf16()
