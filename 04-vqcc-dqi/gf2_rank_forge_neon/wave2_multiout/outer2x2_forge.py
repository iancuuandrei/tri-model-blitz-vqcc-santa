"""Export 2x2 outer-product tensors (a*x, a*y, b*x, b*y) over GF(4), GF(8), GF(16)!
By lifting via a1_ec00 (14 GF(4) pts), P^1(GF(8)) (7 pts), or P^1(GF(16)) (5 pts):
  - outer2x2_GF4  R=11 => 14*11 = 154T (38.5 T/mul!), R=10 => 14*10 = 140T (35.0 T/mul!)
  - outer2x2_GF16 R=30 =>  5*30 = 150T (37.5 T/mul!), R=28 =>  5*28 = 140T (35.0 T/mul!)
  - outer2x2_GF8  R=22 =>  7*22 = 154T (38.5 T/mul!), R=21 =>  7*21 = 147T (36.75 T/mul!)"""
from pathlib import Path
OUT = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\gf2_rank_forge_neon\wave2_multiout\seeds")

def gf_mul(a, b, n, mod):
    r = 0
    while b:
        if b & 1: r ^= a
        b >>= 1; a <<= 1
        if a >> n: a ^= mod
    return r

def export_outer2x2(name, d, mod):
    # (a, b) in GF(2^d)^2, (x, y) in GF(2^d)^2 -> (a*x, a*y, b*x, b*y) in GF(2^d)^4
    mask = (1 << d) - 1
    terms = []
    for i in range(2 * d):
        a = (1 << i) & mask; b = (1 << i) >> d
        for j in range(2 * d):
            x = (1 << j) & mask; y = (1 << j) >> d
            w = (gf_mul(a, x, d, mod)
                 | (gf_mul(a, y, d, mod) << d)
                 | (gf_mul(b, x, d, mod) << (2 * d))
                 | (gf_mul(b, y, d, mod) << (3 * d)))
            if w:
                terms.append((1 << i, 1 << j, w))
    p = OUT / f"{name}.txt"
    with p.open("w") as f:
        f.write(f"{2*d} {2*d} {4*d} {len(terms)}\n")
        for u, v, w in terms: f.write(f"{u:x} {v:x} {w:x}\n")
    print(f"[EXPORTED] {name}: ({2*d}x{2*d}->{4*d}) init_R={len(terms)}", flush=True)

export_outer2x2("outer2x2_gf4", 2, 0x7)
export_outer2x2("outer2x2_gf8", 3, 0xB)
export_outer2x2("outer2x2_gf16", 4, 0x13)
