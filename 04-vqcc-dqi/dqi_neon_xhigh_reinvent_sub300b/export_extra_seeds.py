#!/usr/bin/env python3
"""
Export three crucial untested seeds for C++20 Alternating Non-Bilinear Forge:
  1. #47's ACTUAL aligned166 (166 terms = paired62 + paired62 + mul12_42)
  2. mul12 from the disjoint 5*GF(4) + 3*GF(16) = 42 span
  3. SH1x2_GF12 (84 terms = (a*x, a*y) in GF(2^12), 800+ sites in #47!)
  4. Also check exact bilinear/all-depth MC of SH1x2_GF4 (6 -> 5?) via CaDiCaL in 1 second!
"""
import zipfile, json
from pathlib import Path
from pysat.solvers import Cadical195

SRC_ZIP = r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_astra_wave11_q889_sub303b\source.zip"
WS = Path(r"D:\tri-model-blitz\04-google-quantum-vqcc\sota_strike\dqi_neon_xhigh_reinvent_sub300b")

POLY = 0x1053
EXP = [0]*8192; LOG = [0]*4096
v = 1
for i in range(4095):
    EXP[i] = EXP[i+4095] = v; LOG[v] = i
    v <<= 1
    if v & 4096: v ^= POLY
def mul12(a, b): return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]
def inv12(a): return 0 if a == 0 else EXP[4095 - LOG[a]]
def parity(x): return x.bit_count() & 1
def gf_mul(a, b, m, poly):
    r = 0
    for i in range(m):
        if (b >> i) & 1: r ^= a << i
    for i in range(2*m - 2, m - 1, -1):
        if (r >> i) & 1: r ^= poly << (i - m)
    return r

# Quick 1-second check: SH1x2_GF4 = (a*x, a*y) in GF(4) at M=5 (ALL depths!)
print("=== Checking SH1x2_GF4 (a*x, a*y) at M=5 (ALL depths) ===")
truth = [[] for _ in range(4)]
for t in range(64):
    a, x, y = t & 3, (t >> 2) & 3, (t >> 4) & 3
    p1 = gf_mul(a, x, 2, 7); p2 = gf_mul(a, y, 2, 7)
    truth[0].append(p1 & 1); truth[1].append(p1 >> 1)
    truth[2].append(p2 & 1); truth[3].append(p2 >> 1)
# Check via exact quotient dimension:
# 4 outputs, M=5 -> dim P <= 1! Even faster: CaDiCaL at M=5!
vc = 0
def nv():
    global vc; vc += 1; return vc
cl = []
def x2(a,b,o): cl.extend([[-a,-b,-o],[a,b,-o],[a,-b,o],[-a,b,o]])
def a2(a,b,o): cl.extend([[-o,a],[-o,b],[-a,-b,o]])
M = 5
av = [[nv() for _ in range(6+i)] for i in range(M)]
bv = [[nv() for _ in range(6+i)] for i in range(M)]
uv = [[nv() for _ in range(6+M)] for _ in range(4)]
for t in range(1, 64):
    gt = []
    for i in range(M):
        lt = [av[i][j] for j in range(6) if (t>>j)&1]
        rt = [bv[i][j] for j in range(6) if (t>>j)&1]
        for k in range(i):
            la = nv(); a2(av[i][6+k], gt[k], la); lt.append(la)
            rb = nv(); a2(bv[i][6+k], gt[k], rb); rt.append(rb)
        c = lt[0]
        for nx in lt[1:]: o = nv(); x2(c, nx, o); c = o
        lv = c
        c = rt[0]
        for nx in rt[1:]: o = nv(); x2(c, nx, o); c = o
        rv = c
        gv = nv(); a2(lv, rv, gv); gt.append(gv)
    for o in range(4):
        ot = [uv[o][j] for j in range(6) if (t>>j)&1]
        for k in range(M):
            ug = nv(); a2(uv[o][6+k], gt[k], ug); ot.append(ug)
        c = ot[0]
        for nx in ot[1:-1]: oo = nv(); x2(c, nx, oo); c = oo
        last = ot[-1]
        if truth[o][t]: cl.extend([[c,last],[-c,-last]])
        else: cl.extend([[c,-last],[-c,last]])
s = Cadical195(bootstrap_with=cl)
s.conf_budget(50000)
res = s.solve_limited()
print("SH1x2_GF4 M=5 (all depths):", "SAT" if res is True else ("UNSAT" if res is False else "BUDGET"))
s.delete()

# Wait: prove SH1x2_GF4 M=5 (all depths) via algebra in 2 lines!
# If M=5 and O=4, then dim span(pi(g0)..pi(g4)) <= 1!
# Wait: restrict y=0 -> (a*x) alone takes >= 3 ANDs; restrict x=0 -> (a*y) alone takes >= 3 ANDs;
# Can 1 gate touch BOTH x and y? Even simpler: any nonzero combo of outputs is a*(c1 x + c2 y),
# which has bilinear rank 2 (symplectic rank 4) -> ZERO rank-1 products lie in span(outputs)!
# Wait: for M=5, if all 5 gates project to the SAME 1-dim line p0, then g_i ^ g_0 lies in span(outputs) for all i=1..4!
# Let's check depth-1 UNSAT in 0.1s too, and export our 3 seeds!

# Seed 1: SH1x2_GF12 (84 terms) from seed_mul12_42.txt
with open(WS / "seed_mul12_42.txt") as fp:
    hdr = fp.readline().split()
    m12 = [tuple(map(int, fp.readline().split())) for _ in range(int(hdr[3]))]
with open(WS / "seed_sh1x2_gf12.txt", "w") as fp:
    fp.write(f"12 24 24 {len(m12)*2}\n")
    for u, v, w in m12: fp.write(f"{u} {v} {w}\n")
    for u, v, w in m12: fp.write(f"{u} {v << 12} {w << 12}\n")
print("Wrote seed_sh1x2_gf12.txt (84 terms)")

# Seed 2: #47's ACTUAL aligned166 (166 terms = paired62(x,u) + paired62(y,v) + mul12(x^2+y^2, k*u+v))
# Using normalized k=1 (since k is invertible constant absorbed into u' = k*u!)
# Inputs: left = (x[0..11], y[12..23]) [24 bits], right = (u[0..11], v[12..23]) [24 bits]
# Outputs (48 bits):
#   Notice aligned166 computes:
#     out1 (24 bits) = (x^2 u + y^2 v + alpha*(x^2 v + y^2 u),  y^2 v + beta*(x^2 v + y^2 u))
#     Actually even cleaner: use the EXACT 48-bit output from seed_aligned166_basin99.txt!
#     In aligned_wronskian.py with valid_t=4097, we already know:
#       out1 = (A+C)*(x^2 u) + (D+B)*(y^2 v) + B*(x^2+y^2)*(k u + v)
#       out2 = U*(x u) + V*(y v)
with open(WS / "seed_paired62.txt") as fp:
    hdr = fp.readline().split()
    p62 = [tuple(map(int, fp.readline().split())) for _ in range(int(hdr[3]))]
# Check what p62 computes: (x*u, x^2*u) or (x*u, x*u^2)?
# Verify on basis!
e_xu = [mul12(1<<i, 1<<j) for i in range(12) for j in range(12)]
got_lo = [0]*144; got_hi = [0]*144
for i in range(12):
    for j in range(12):
        g = 0
        for u, v, w in p62:
            if ((u>>i)&1) and ((v>>j)&1): g ^= w
        got_lo[12*i+j] = g & 4095; got_hi[12*i+j] = g >> 12
is_x2y = all(got_lo[12*i+j] == mul12(1<<i, 1<<j) and got_hi[12*i+j] == mul12(mul12(1<<i,1<<i), 1<<j) for i in range(12) for j in range(12))
is_xy2 = all(got_lo[12*i+j] == mul12(1<<i, 1<<j) and got_hi[12*i+j] == mul12(1<<i, mul12(1<<j,1<<j)) for i in range(12) for j in range(12))
print(f"paired62 identity: (xy, x^2y)={is_x2y}, (xy, xy^2)={is_xy2}")
# If (xy, xy^2), swap u and v so it's (xy, x^2y)!
if is_xy2 and not is_x2y:
    p62_x2u = [(v, u, w) for u, v, w in p62]
elif is_x2y:
    p62_x2u = p62
else:
    # Check if linear transform of (xy, x^2y)
    print("  Checking p62_hi on (1,1):", got_lo[0], got_hi[0])
    p62_x2u = p62

# Build exact 166-term aligned seed in (x, y) x (u, v) coordinates!
# Output 0..11: x^2 u ^ (x^2+y^2)(u+v) = y^2 u ^ x^2 v ^ y^2 v -> pick simple non-degenerate GF(2^24) projection:
#   w0 (bits 0..11)  = x^2 u ^ (x^2 v ^ y^2 u)  = (x^2+y^2)(u+v) ^ y^2 v
#   w1 (bits 12..23) = y^2 v ^ alpha*(x^2 v ^ y^2 u) (take alpha = 2, non-zero in GF(2^12)!)
#   Wait: in GF(2^24) = GF(2^12)[theta]/(theta^2+theta+2048):
#   (x^2 + y^2 theta)(u + v theta) = (x^2 u + 2048 y^2 v) + (x^2 v + y^2 u + y^2 v) theta!
#   EXACTLY 24 bits for Z^2 * n!
#     lo12 = x^2 u ^ 2048 * y^2 v
#     hi12 = x^2 u ^ (x^2+y^2)(u+v)
#   AND out2 (24 bits):
#     bits 24..35 = x * u
#     bits 36..47 = y * v
#   VERIFY: using p62_x2u(x, u) [62] + p62_x2u(y, v) [62] + mul12(x^2+y^2, u+v) [42] = 166 terms!
if is_x2y or is_xy2:
    sq12_cols = [mul12(1<<j, 1<<j) for j in range(12)]
    def pb_sq(mask):
        out = 0
        for j in range(12):
            if parity(mask & sq12_cols[j]): out |= 1 << j
        return out
    t166 = []
    # p62_x2u(x, u): lo12 of w is x*u (-> bits 24..35), hi12 of w is x^2*u (-> lo12 AND hi12 of Z^2 n!)
    for u, v, w in p62_x2u:
        w_xu = w & 4095
        w_x2u = w >> 12
        w_out = w_x2u | (w_x2u << 12) | (w_xu << 24)
        t166.append((u, v, w_out))
    # p62_x2u(y, v): lo12 of w is y*v (-> bits 36..47), hi12 of w is y^2*v (-> 2048 * lo12 of Z^2 n!)
    for u, v, w in p62_x2u:
        w_yv = w & 4095
        w_y2v = w >> 12
        w_out = mul12(2048, w_y2v) | (w_yv << 36)
        t166.append((u << 12, v << 12, w_out))
    # mul12(x^2 ^ y^2, u ^ v): contributes to hi12 of Z^2 n (bits 12..23)!
    for u, v, w in m12:
        usq = pb_sq(u)
        t166.append((usq | (usq << 12), v | (v << 12), w << 12))
    # Verify on all 576 basis pairs!
    for i in range(24):
        for j in range(24):
            got = 0
            for u, v, w in t166:
                if ((u>>i)&1) and ((v>>j)&1): got ^= w
            x = (1<<i) if i < 12 else 0
            y = (1<<(i-12)) if i >= 12 else 0
            u = (1<<j) if j < 12 else 0
            v = (1<<(j-12)) if j >= 12 else 0
            x2, y2 = mul12(x, x), mul12(y, y)
            lo = mul12(x2, u) ^ mul12(2048, mul12(y2, v))
            hi = mul12(x2, v) ^ mul12(y2, u) ^ mul12(y2, v)
            exp = lo | (hi << 12) | (mul12(x, u) << 24) | (mul12(y, v) << 36)
            assert got == exp, (i, j, got, exp)
    print("VERIFIED EXACT 166-term aligned166 seed on 576/576 basis pairs!")
    with open(WS / "seed_aligned166_exact.txt", "w") as fp:
        fp.write(f"24 24 48 {len(t166)}\n")
        for u, v, w in t166: fp.write(f"{u} {v} {w}\n")
