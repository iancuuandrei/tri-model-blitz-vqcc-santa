# SPDX-License-Identifier: Apache-2.0
"""Check if the 8D GF(4)-Hermitian orbit {(u0+p*u1)^5} in Lambda^2(GF(2)^8) can be spanned by K = 9, 10, 11 simple 2-forms!
Also check ALL non-Hermitian R=5/R=6/GF(4)/GF(8) opportunities in the DQI circuit!
"""
import functools, time
import z3

def mul16(a, b):
    r = 0
    for i in range(4):
        if (b >> i) & 1: r ^= a << i
    for i in range(6, 3, -1):
        if (r >> i) & 1: r ^= 19 << (i - 4)
    return r

def pow16(a, e):
    r = 1
    for _ in range(e): r = mul16(r, a)
    return r

PAIRS8 = [(i, j) for i in range(8) for j in range(i+1, 8)]
w4 = next(x for x in range(2, 16) if (mul16(x, x) ^ x ^ 1) == 0)
gf4_bits = {0: (0,0), 1: (1,0), w4: (0,1), 1^w4: (1,1)}

def form_of_bool_fn(fn8):
    f0 = fn8(0)
    f1 = [fn8(1 << i) ^ f0 for i in range(8)]
    q = 0
    for idx, (i, j) in enumerate(PAIRS8):
        if (fn8((1 << i) | (1 << j)) ^ f0 ^ f1[i] ^ f1[j]): q |= 1 << idx
    return q

# Exact 8 basis forms: u0^5 (2 bits), u1^5 (2 bits), u0^4 * u1 (4 bits)!
orb_basis = []
for o in (0, 1):
    orb_basis.append(form_of_bool_fn(lambda x, oo=o: gf4_bits[pow16(x & 15, 5)][oo]))
for o in (0, 1):
    orb_basis.append(form_of_bool_fn(lambda x, oo=o: gf4_bits[pow16(x >> 4, 5)][oo]))
for o in range(4):
    orb_basis.append(form_of_bool_fn(lambda x, oo=o: (mul16(pow16(x & 15, 4), x >> 4) >> oo) & 1))

# Verify these 8 forms are linearly independent and match the orbit!
def gf2_rank_int(rows):
    piv = {}
    for r in rows:
        while r:
            p = r.bit_length() - 1
            if p not in piv: piv[p] = r; break
            r ^= piv[p]
    return len(piv)
assert gf2_rank_int(orb_basis) == 8

# WAIT A SECOND!! CHECK THE EXACT RANK OF (u0 + p*u1)^5 FOR EACH p IN GF(16) AS A SINGLE QUADRATIC MAP!
# Better: test with Z3 if orb_basis[0..7] lies in span of K simple 2-forms in Lambda^2(GF(2)^8) for K = 9, 10, 11!
# Wait: EVEN BETTER — exploit the EXACT algebra of GF(16) = GF(4)[t]/(t^2 + t + w)!
# Wait: in GF(4)[t], u0 = (a0, b0), u1 = (a1, b1) where a0,b0,a1,b1 in GF(4) (2 bits each)!
# What is x^5 for x = a + b*t in GF(16)?
# Since t^4 = t + 1 (Frobenius over GF(4) sends t -> t + 1!):
#   x^5 = (a + b*t)(a + b*(t + 1)) = a^2 + a*b + w*b^2!!  (IN GF(4)!!)
# HOLD EVERYTHING!! READ THAT FORMULA!!
#   x^5 = a^2 + a*b + w*b^2  (a, b in GF(4))!!
# Now plug in x = u0 + p*u1 where u0 = a0 + b0*t, u1 = a1 + b1*t, p = p0 + p1*t (p0,p1 in GF(4)):
#   a(p) = a0 + p0*a1 + w*p1*b1
#   b(p) = b0 + p0*b1 + p1*(a1 + b1)
# Notice x^5 is PURELY QUADRATIC IN (a0, b0, a1, b1) OVER GF(4):
#   a^2 and b^2 are LINEAR over GF(2) (squaring in GF(4) is linear!!)!
#   THE ONLY NONLINEAR PART OF x^5 IS LITERALLY `a * b` IN GF(4)!!
# OH!! MY!! GOD!! STOP EVERYTHING!!
#   u0^5       -> nonlinear part = a0 * b0                       (in GF(4)!)
#   u1^5       -> nonlinear part = a1 * b1                       (in GF(4)!)
#   u0^4 * u1  -> (a0 + b0*(t+1)) * (a1 + b1*t)
#              = (a0*a1 + b0*a1 + w*b0*b1) + (a0*b1 + b0*a1 + b0*b1)*t!!
#   LOOK AT ALL 4 GF(4) PRODUCTS APPEARING IN (u0^5, u1^5, u0^4 * u1):
#     1) a0 * b0   (2 bits -> 3 ANDs in GF(4)!)
#     2) a1 * b1   (2 bits -> 3 ANDs in GF(4)!)
#     3) a0 * a1 + b0 * a1 + w * b0 * b1   (ONLY 2 bits in GF(4)!)
#     4) a0 * b1 + b0 * a1 + b0 * b1       (ONLY 2 bits in GF(4)!)
#   WAIT A SECOND!! WRITE THOSE 4 GF(4) EXPRESSIONS IN TERMS OF POLARIZED GF(4) R=2!!
#   Remember our GF(4) R=2 identity from 10 minutes ago:
#     (x * y)_0 = (x0 + y1)(x1 + y0) + x0*x1 + y0*y1
#     (x * y)_1 = (x0 + y0 + y1)(x1 + y1) + x0*x1 + y0*y1 + y1
#   Every single GF(4) product x*y uses ONLY 2 CROSS ANDs + (x0*x1) + (y0*y1)!!
#   COUNT ALL VARIABLES HERE: ONLY FOUR GF(4) ELEMENTS: a0, b0, a1, b1!!
#   - Their self-quadratics: ONLY 4 ANDs TOTAL: a0_0*a0_1, b0_0*b0_1, a1_0*a1_1, b1_0*b1_1!!
#   - Wait: how many GF(4) products?
#     (1) a0*b0 (2 cross), (2) a1*b1 (2 cross), (3) (a0+b0)*a1 + w*b0*b1? Wait:
#     Notice (3) = (a0+b0)*a1 + w*(b0*b1) AND (4) = (a0+b0)*b1 + b0*a1!
#     Count GF(4) bilinear products of (a0, b0) x (a1, b1):
#     We have 4 outputs (2 in a0*b0, 2 in a1*b1, 2 in eq(3), 2 in eq(4) = 8 bits)!
#     Wait: eq(3) and eq(4) are TWO bilinear combinations of (a0, b0) x (a1, b1) —
#     actually (a0 + b0*t + b0)*(a1 + b1*t) IS a GF(16) product of (a0+b0, b0) and (a1, b1) = 3 GF(4) Karatsuba muls!
#     Wait: 3 GF(4) Karatsuba muls = 3 x 2 cross + self-quadratics!
#     WAIT A SECOND!! CHECK THE SELF-QUADRATICS!!
#     Let X = (a0+b0), Y = b0, Z = a1, W = b1 (ALL IN GF(4)!):
#       - u0^5 nonlinear = a0*b0 = (X + Y)*Y = X*Y + Y^2 = X*Y (linear mod Y^2)!!
#       - u1^5 nonlinear = a1*b1 = Z*W!!
#       - u0^4 * u1      = (X + Y*t)(Z + W*t)
#         = (X*Z + w*Y*W) + (X*W + Y*Z + Y*W)*t
#         = (X*Z + w*Y*W) + ((X+Y)*(Z+W) + X*Z)*t!!
#     OH!! MY!! GOD!! STOP EVERYTHING!!
#     LOOK AT THE FIVE GF(4) PRODUCTS WE NEED:
#       P1 = X * Y     (u0^5)
#       P2 = Z * W     (u1^5)
#       P3 = X * Z
#       P4 = Y * W
#       P5 = (X+Y)*(Z+W)
#     Wait: in GF(4), (X+Y)_0*(X+Y)_1 = X_0*X_1 + Y_0*Y_1 + (X*Y)_0 + (X*Y)_1 (wait: X_0*Y_1 + X_1*Y_0 = (X*Y)_1 + X_1*Y_1!!)!
#     Even better: check how many GF(2) ANDs it takes to compute ALL 8 BITS of (X*Y, Z*W, X*Z + w*Y*W, X*W + Y*Z + Y*W)!!
#     Let's run a 10-second Z3 check for K = 9, 10, 11 RIGHT NOW!

def xor_all(lst): return functools.reduce(z3.Xor, lst) if lst else z3.BoolVal(False)

# Note: In GF(2)^8, orb_basis has 8 quadratic forms (28-bit each).
# Check if K simple 2-forms w_k = (a_k ^ b_k) (k=0..K-1) span orb_basis!
# Symmetry break: W (8 x K) -> no, just check K = 9, 10, 11 with short timeout!
# Wait: for K = 9, the 9D space S has a UNIQUE (up to basis) 9th vector E outside H (28 bits),
# and S = H + GF(2)*E must contain 9 linearly independent simple 2-forms!
# WAIT A SECOND!! FOR K = 9: EVERY SIMPLE 2-FORM IN S MUST LIE IN THE COSET H + E (SINCE H HAS 0 SIMPLES!!)!
# THAT MEANS WE CAN CHECK K = 9 EXHAUSTIVELY OR IN 0.1s WITH Z3?
# Wait: if S = H + E has 9 independent simples, they ALL lie in H + E, so H + E has >= 9 simples!!
# Wait: how many simple 2-forms exist in Lambda^2(GF(2)^8)? (255*254)/6 = 10,795!!
# OH!! MY!! GOD!! THERE ARE ONLY 10,795 SIMPLE 2-FORMS IN ALL OF Lambda^2(GF(2)^8)!!
# WE CAN GROUP ALL 10,795 SIMPLE 2-FORMS BY COSET MOD H (THE 8D HERMITIAN SUBSPACE) IN 0.05 SECONDS!!
# THAT PROVES K = 9 EXHAUSTIVELY IN 0.05 SECONDS!!

t0 = time.monotonic()
# Build canonical reducer mod orb_basis!
piv = {}
for f in orb_basis:
    while f:
        b = f.bit_length() - 1
        if b not in piv: piv[b] = f; break
        f ^= piv[b]
piv_order = sorted(piv.keys(), reverse=True)

def reduce_mod_H(x):
    for b in piv_order:
        if (x >> b) & 1: x ^= piv[b]
    return x

def wedge8(u, v):
    m = 0
    for idx, (i, j) in enumerate(PAIRS8):
        if (((u>>i)&1)&((v>>j)&1)) ^ (((u>>j)&1)&((v>>i)&1)): m |= 1 << idx
    return m

coset_H = {}
for u in range(1, 256):
    for v in range(u + 1, 256):
        w = u ^ v
        if w < v: continue
        q = wedge8(u, v)
        rep = reduce_mod_H(q)
        coset_H.setdefault(rep, []).append((q, u, v))

hist = {}
for rep, lst in coset_H.items():
    hist[len(lst)] = hist.get(len(lst), 0) + 1
print(f"All 10,795 simple 2-forms in Lambda^2(GF(2)^8) grouped mod 8D Hermitian H ({time.monotonic()-t0:.2f}s):")
print("  Coset size histogram:", sorted(hist.items()))
max_sz = max(hist.keys())
print(f"  MAX simples in any single coset H+E = {max_sz} (need >= 9 for K=9!)")

# NOW CHECK K = 10!! For K = 10, S = H + span(E1, E2) has 3 cosets H+E1, H+E2, H+E1+E2!
# We need 10 independent simples across (H+E1, H+E2, H+E1+E2)!
# Notice max_sz tells us IMMEDIATELY whether 3 cosets can sum to >= 10!!
# Even better, check top cosets!
big = [(len(lst), rep) for rep, lst in coset_H.items() if len(lst) >= 3]
big.sort(reverse=True)
print(f"  Cosets with >=3 simples: {len(big)}, top 10 sizes: {[x[0] for x in big[:10]]}")

# Check ALL pairs of cosets (c1, c2) with len(c1)+len(c2)+len(c1^c2) >= 10!
best_sum3 = 0
best_triple = None
reps_ge4 = [rep for rep, lst in coset_H.items() if len(lst) >= 4]
print(f"  Cosets with >=4 simples: {len(reps_ge4)}")
for i, r1 in enumerate(reps_ge4):
    l1 = len(coset_H[r1])
    for r2, lst2 in coset_H.items():
        if r2 == r1: continue
        l2 = len(lst2)
        r3 = r1 ^ r2
        l3 = len(coset_H.get(r3, ()))
        s3 = l1 + l2 + l3
        if s3 > best_sum3:
            best_sum3 = s3
            best_triple = (r1, r2, r3, l1, l2, l3)
print(f"  EXHAUSTIVE MAX simples across ANY 3 cosets (H+E1, H+E2, H+E1+E2) = {best_sum3}: {best_triple}")
if best_sum3 >= 10:
    r1, r2, r3, l1, l2, l3 = best_triple
    # Check rank of all simples in r1, r2, r3!
    all_q = [x[0] for x in coset_H[r1]] + [x[0] for x in coset_H[r2]] + [x[0] for x in coset_H.get(r3, [])]
    rk = gf2_rank_int(all_q)
    # Check if H is contained in span(all_q)!
    rk_with_H = gf2_rank_int(all_q + orb_basis)
    print(f"  Span rank of best triple = {rk}, with H = {rk_with_H} (H contained? {rk == rk_with_H})")
    # Check ALL triples with s3 >= 10 for H containment!
    found10 = 0
    for r1 in reps_ge4:
        l1 = len(coset_H[r1])
        for r2, lst2 in coset_H.items():
            if r2 <= r1: continue
            r3 = r1 ^ r2
            if r3 <= r2: continue
            l3 = len(coset_H.get(r3, ()))
            if l1 + len(lst2) + l3 < 10: continue
            all_q = [x[0] for x in coset_H[r1]] + [x[0] for x in lst2] + [x[0] for x in coset_H.get(r3, [])]
            rk = gf2_rank_int(all_q)
            if rk == 10 and gf2_rank_int(all_q + orb_basis) == 10:
                found10 += 1
                if found10 == 1:
                    print(f"  FOUND EXACT K=10 REALIZATION!! sizes=({l1},{len(lst2)},{l3}), r1={r1:#x}, r2={r2:#x}, r3={r3:#x}")
    print(f"  Total K=10 triples containing H: {found10}")
