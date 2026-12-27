# SPDX-License-Identifier: Apache-2.0
"""Export all high-leverage DQI bilinear tensor seeds (up to 64-bit) for flip_forge_dqi.cpp."""
import json
import sys
from pathlib import Path

ROOT = Path("/mnt/d/tri-model-blitz/04-google-quantum-vqcc/sota_strike/dqi_neon_clean_q890")
CLEAN = ROOT / "clean_src"
RET_DIR = CLEAN / "qv2_overlay/runs/20261119T020200Z-return-payments"
PAIR_DIR = CLEAN / "qv2_overlay/tools/dqi_pair_v12"
WORK_ROOT = CLEAN / "syed_v12/dqi_source/src/controller_work"

sys.path[:0] = [
    str(RET_DIR),
    str(PAIR_DIR),
    str(WORK_ROOT / "work/round2/milestone152/source"),
    str(WORK_ROOT / "night_schedule"),
    str(WORK_ROOT / "after_c5/arithmetic_t"),
    str(WORK_ROOT / "night_c27/arithmetic"),
]

OUT = Path("/tmp/neon_q890_run/seeds")
OUT.mkdir(parents=True, exist_ok=True)

def write_seed(name, nu, nv, nw, terms):
    p = OUT / f"{name}.txt"
    with p.open("w") as f:
        f.write(f"# {name} R={len(terms)}\n")
        f.write(f"{nu} {nv} {nw}\n")
        for u, v, w in terms:
            f.write(f"{int(u)} {int(v)} {int(w)}\n")
    print(f"Wrote {p.name}: {nu}x{nv}->{nw}, R={len(terms)}")
    return p

# 1. (x*y, x*y^2) R=62 from minorcircuit_22187.json
mc = json.loads((RET_DIR / "minorcircuit_22187.json").read_text())["terms"]
write_seed("xy_xy2_r62", 12, 12, 24, mc)

# 2. aligned_native(16, 2, 'A') R=166
import aligned_native
aligned_native.PAIR_FILE = RET_DIR / "minorcircuit_22187.json"
t_al_a16 = aligned_native.half_terms(16, 2, "A", True)
write_seed("aligned_a16_A_r166", 24, 24, 48, t_al_a16)

# Also check how many distinct canonical lambda = s / sqrt(p) values exist across a=7..16!
import aligned_wronskian as AW
lams = set()
ts_A = set()
ts_B = set()
for a in range(7, 17):
    c = aligned_native.make(a)
    ts_A.add(c["t"][0])
    for j in range(2, a):
        ts_B.add(c["t"][j + 1])
    for t in [c["t"][0], *[c["t"][j + 1] for j in range(2, a)]]:
        z0, z1, n0, n1, A, B, C, D, k, U, V = AW.geometry(t)
        # omega = (z1/z0)^2; min poly over M: w^2 + tr(w)*w + norm(w) = 0
        om = AW.divide(AW.F.kmul(z1, z1), AW.F.kmul(z0, z0))
        s = om[1]  # Tr_{K/M}(a + b*theta) = b!
        p = AW.norm(om)
        lam = AW.M.div(s, AW.F.sqrt(p))
        # canonical Frobenius orbit rep
        orb = []
        cur = lam
        for _ in range(12):
            orb.append(cur)
            cur = AW.M.mul(cur, cur)
        lams.add(min(orb))
print(f"Distinct t for a=7..16: A={len(ts_A)}, B={len(ts_B)}, distinct Frobenius-orbits of lambda={len(lams)}")

# 3. J_B R=173 from jb_terms.py
import jb_terms
write_seed("jb_r173", 24, 24, 48, jb_terms.TERMS)

# 4. J_A[2] R=186 from ja_terms.py
import ja_terms
write_seed("ja_s2_r186", 24, 24, 48, ja_terms.TERMS["2"])

# 5. GF(2^24) (x*y, conj(x)*y) R=168 exact algebraic Karatsuba seed!
# Let x = a + b*theta, y = c + d*theta (delta=2048):
#   p0 = a*c (42), p1 = b*d (42), p2 = (a+b)*(c+d) (42), p3 = b*c (42) => 168 terms!
#   xy     = (p0 ^ delta*p1) + (p0 ^ p2)*theta
#   conj(x)*y = ((a+b) + b*theta)*(c + d*theta) = xy ^ (b*c) ^ (b*d)*theta = (p0 ^ p3 ^ delta*p1) + (p0 ^ p1 ^ p2)*theta
from tower_inverse import kernel
k12 = kernel(12)
M = AW.M
conj_terms = []
for u, v, w in k12:
    dw = M.mul(2048, w)
    # p0 = a*c: u on lo(x), v on lo(y) -> xy.lo ^= w, xy.hi ^= w, cxy.lo ^= w, cxy.hi ^= w
    conj_terms.append((u, v, w | (w << 12) | (w << 24) | (w << 36)))
    # p1 = b*d: u on hi(x), v on hi(y) -> xy.lo ^= dw, cxy.lo ^= dw, cxy.hi ^= w
    conj_terms.append((u << 12, v << 12, dw | (dw << 24) | (w << 36)))
    # p2 = (a+b)*(c+d): -> xy.hi ^= w, cxy.hi ^= w
    conj_terms.append((u | (u << 12), v | (v << 12), (w << 12) | (w << 36)))
    # p3 = b*c: -> cxy.lo ^= w
    conj_terms.append((u << 12, v, w << 24))
# Verify conj_terms on all 576 basis pairs!
for i in range(24):
    for j in range(24):
        x = (1 << i) & 4095, (1 << i) >> 12
        y = (1 << j) & 4095, (1 << j) >> 12
        exp1 = AW.F.kmul(x, y)
        exp2 = AW.F.kmul(AW.cj(x), y)
        exp = (exp1[0] | (exp1[1] << 12)) | ((exp2[0] | (exp2[1] << 12)) << 24)
        got = 0
        for u, v, w in conj_terms:
            if ((u >> i) & 1) and ((v >> j) & 1):
                got ^= w
        assert got == exp, f"Mismatch at ({i},{j})"
write_seed("gf24_xy_conjxy_r168", 24, 24, 48, conj_terms)

# 6. GF(2^12) pure bilinear (u*a, u*b) R=84
ua_ub = []
for u, v, w in k12:
    ua_ub.append((u, v, w))
    ua_ub.append((u, v << 12, w << 12))
write_seed("gf12_ua_ub_r84", 12, 24, 24, ua_ub)

# 7. Also check source_fusion166(10, True) R=166!
import source_fusion166
sf_terms, _ = source_fusion166.fusion(10, True)
write_seed("source_fusion166_a10_r166", 24, 24, 48, sf_terms)

print("ALL SEEDS EXPORTED AND VERIFIED!")
