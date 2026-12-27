#!/usr/bin/env python3
"""
Check 1: Exact algebra of split-root final_cells when D(sqrt(r)) == 0!
         Is w_in determined or free (explaining escrow banks)?
Check 2: Exact Randriambololona-Oesterle-Weil curve complexity check for GF(2^12) (g=0..20)
         and GF(2^24) (g=0..15) with multiplicities t^1, t^2, t^3, t^4!
Check 3: Exact bilinear rank of F_2[t]/(t^k) (k=2..6) and F_4[t]/(t^2)!
"""
import random

POLY = 0x1053
EXP = [0] * 8192
LOG = [0] * 4096
v = 1
for i in range(4095):
    EXP[i] = EXP[i + 4095] = v; LOG[v] = i
    v <<= 1
    if v & 4096: v ^= POLY

def mul(a, b): return 0 if (a == 0 or b == 0) else EXP[LOG[a] + LOG[b]]
def inv(a): return 0 if a == 0 else EXP[4095 - LOG[a]]
def div(a, b): return 0 if a == 0 else EXP[LOG[a] + 4095 - LOG[b]]
def sq(a): return mul(a, a)
def sqrt12(a): return 0 if a == 0 else EXP[(LOG[a] * 2048) % 4095]
def peval(p, x):
    acc = 0
    for c in reversed(p): acc = mul(acc, x) ^ c
    return acc
def padd(a, b):
    n = max(len(a), len(b))
    return [(a[i] if i < len(a) else 0) ^ (b[i] if i < len(b) else 0) for i in range(n)]
def pmul(a, b):
    out = [0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        if x:
            for j, y in enumerate(b):
                if y: out[i + j] ^= mul(x, y)
    return out
def pdivmod(a, b):
    a = list(a)
    while len(b) > 1 and b[-1] == 0: b = b[:-1]
    db = len(b) - 1; ib = inv(b[-1])
    q = [0] * max(1, len(a) - db)
    for i in range(len(a) - 1, db - 1, -1):
        if a[i]:
            f = mul(a[i], ib); q[i - db] = f
            for j in range(db + 1): a[i - db + j] ^= mul(f, b[j])
    return q, a[:db]

# CHECK 1: Split-root final_cells when D(sqrt(r0)) == 0!
print("=== CHECK 1: SPLIT-ROOT final_cells WHEN D(sqrt(r0)) == 0 ===")
rng = random.Random(123)
pairs = [(2*i + 2, 2*i + 3) for i in range(8)]
polys_m = [[mul(r0, r1), r0 ^ r1, 1] for r0, r1 in pairs]
r_hit = pairs[0][0]
sr_hit = sqrt12(r_hit)

for trial in range(5):
    # Force sr_hit to be an error location of D(x) (weight 35)
    others = rng.sample([x for x in range(1, 4096) if x != sr_hit], 34)
    locs = [sr_hit] + others
    # Error values e_j in GF(4096)*
    errs = [rng.randrange(1, 4096) for _ in range(35)]
    D = [1]
    for a in locs: D = pmul(D, [a, 1])
    # Compute Forney evaluator N(x) = sum_j e_j * D(x)/(x - a_j)
    N = [0] * 35
    for a, e in zip(locs, errs):
        q_j, rem_j = pdivmod(D, [a, 1])
        assert rem_j == [0]
        for k in range(len(q_j)): N[k] ^= mul(e, q_j[k])
    # Split into A, Be, U, W, H
    A = [sqrt12(D[2*k + 1]) for k in range(18)]
    Be = [sqrt12(D[2*k]) for k in range(18)]
    qt = div(Be[-1], A[-1])
    B = [Be[k] ^ mul(qt, A[k]) for k in range(17)]
    U = [sqrt12(N[2*k]) for k in range(17)]
    W = [sqrt12(N[2*k + 1]) for k in range(17)]
    H = div(sqrt12(N[34]), A[-1])
    U = [U[k] ^ mul(H, A[k]) for k in range(17)]

    # Run fwalk to get CRT coordinates (u_0, w_0) at r_hit
    a_c, b_c = list(A), list(B)
    y_c = [list(U), list(W)]
    frames = []
    ok = True
    for i in range(8):
        r0, r1 = pairs[i]; mi = polys_m[i]
        b0, b1 = peval(b_c, r0), peval(b_c, r1)
        if b0 == 0 or b1 == 0: ok = False; break
        a0, a1 = peval(a_c, r0), peval(a_c, r1)
        q0, q1 = div(a0, b0), div(a1, b1)
        s1 = q1 ^ q0; s0 = q0 ^ mul(s1, r0); rp = [s0, s1]
        c_c, _ = pdivmod(padd(a_c, pmul(rp, b_c)), mi)
        c0, c1 = peval(c_c, r0), peval(c_c, r1)
        if c0 == 0 or c1 == 0: ok = False; break
        qq0, qq1 = div(b0, c0), div(b1, c1)
        t1 = qq1 ^ qq0; t0 = qq0 ^ mul(t1, r0); qp = [t0, t1]
        e_c, _ = pdivmod(padd(b_c, pmul(qp, c_c)), mi)
        hs = []
        new_y = []
        for y in y_c:
            y0, y1 = peval(y, r0), peval(y, r1)
            h0, h1 = div(y0, c0), div(y1, c1)
            k1 = h1 ^ h0; k0 = h0 ^ mul(k1, r0); hp = [k0, k1]
            hs.append(hp)
            yn, _ = pdivmod(padd(y, pmul(c_c, hp)), mi)
            new_y.append(yn)
        frames.append((a_c, b_c, rp, qp, c_c, e_c, mi, hs, (r0, r1)))
        a_c, b_c, y_c = c_c, e_c, new_y
    if not ok: continue
    leaf = [div(y[0], b_c[0]) for y in y_c]
    # Reconstruct S, T and coords xi[k][0] at r_hit
    S = [[], []]; T = [[x] for x in leaf]; P = [1]
    coords = [{}, {}]
    for i in reversed(range(8)):
        a_c, b_c, rp, qp, c_c, e_c, mi, hs, (r0, r1) = frames[i]
        out_s, out_t = [], []
        for k in range(2):
            s_p = padd(pmul(mi, S[k]), padd(pmul(qp, T[k]), pmul(P, hs[k])))
            t_p = padd(pmul(mi, T[k]), pmul(rp, s_p))
            # Eval at r0:
            c0 = peval(c_c, r0); q0 = peval(qp, r0); h0 = peval(hs[k], r0)
            z0 = div(h0, q0)
            raw0 = peval(T[k], r0) ^ mul(peval(P, r0), z0)
            xi0 = div(raw0, c0)
            coords[k][i] = xi0
            out_s.append(s_p); out_t.append(t_p)
        P = pmul(P, mi); S, T = out_s, out_t
    # At r_hit (i=0): check u_in = u + sr_hit * w, w_in = w, s = Be(r_hit) + sr_hit * A(r_hit) == 0!
    u_val, w_val = coords[0][0], coords[1][0]
    a_val = peval(A, r_hit); be_val = peval(Be, r_hit)
    s_val = be_val ^ mul(sr_hit, a_val)
    u_in = u_val ^ mul(sr_hit, w_val)
    w_in = w_val
    # Also check: what is S[0](r_hit) and T[0](r_hit)?
    # Note: u_out = s_val * u_in = 0, w_out = s_val * w_in + a_val * u_in = a_val * u_in!
    # Check if w_in is ZERO or NONZERO!
    print(f"  Trial {trial}: s={s_val} (should be 0), a={a_val}, u_in={u_in}, w_in={w_in}, e_hit={errs[0]}, sqrt(e_hit)={sqrt12(errs[0])}")

# CHECK 2: Exact Oesterle / manYPoints upper bounds on curves over F_2 (g=0..20)
# for Randriambololona multiplicity-3 bilinear rank of GF(2^12):
#   Cost <= 46 + 2g - B1 - B2  (provided 3*B1 + 2*B2 >= 23 + g)
#   and B1 + B2 = (B1 + N2)/2.
print("\n=== CHECK 2: EXACT OESTERLE / MANYPOINTS BOUND FOR GF(2^12) OVER F_2 (g=0..20) ===")
# Known best upper bounds on N_q(g) from manYPoints.org (van der Geer - van der Vlugt / Oesterle):
# N_2(g) = max #C(F_2), N_4(g) = max #C(F_4) (which upper-bounds N_2(C/F_2) = #C(F_4)!)
N_F2_max = {0:3, 1:5, 2:6, 3:7, 4:8, 5:9, 6:10, 7:10, 8:11, 9:12, 10:13, 11:14, 12:15, 13:15, 14:16, 15:17, 16:18, 17:18, 18:19, 19:20, 20:21}
N_F4_max = {0:5, 1:9, 2:10, 3:14, 4:15, 5:18, 6:20, 7:22, 8:24, 9:26, 10:28, 11:30, 12:31, 13:33, 14:35, 15:37, 16:38, 17:40, 18:42, 19:43, 20:45}
for g in range(0, 21):
    b1 = N_F2_max[g]
    n2 = N_F4_max[g]
    # Max possible B1 + B2 = (B1 + N2)/2 (rounded down)
    max_b1_plus_b2 = (b1 + n2) // 2
    min_cost_t3 = 46 + 2 * g - max_b1_plus_b2
    # Also check mult-1 only (if N2 >= 23+g): Cost = 34.5 + (3g - B1)/2
    mult1_cost = 34.5 + (3 * g - b1) / 2.0 if n2 >= 23 + g else 999
    # Wait: if 3*B1 + 2*B2 < 23 + g, we need deg-3/4 places (even more expensive than 2/deg!).
    max_deg_t3 = 3 * b1 + 2 * ((n2 - b1) // 2) # wait: actually B1 + 2*B2 = N2 -> 3*B1+2*B2 = N2 + 2*B1
    cov = (n2 + 2 * b1) >= (23 + g)
    print(f"  g={g:2d}: B1<={b1:2d}, N2<={n2:2d}, B1+B2<={max_b1_plus_b2:2d} | need_deg={23+g:2d}, cov_t3={str(cov):5s} | LB(t3)={min_cost_t3:2d} | LB(t1)={mult1_cost if mult1_cost<999 else '-'}")
